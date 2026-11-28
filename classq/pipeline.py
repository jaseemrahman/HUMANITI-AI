"""End-to-end: recording -> features -> assessment. Temporary files are deleted after each run."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Callable

from . import gemini, judge, media, transcript, vision

Progress = Callable[[float, str], None]


def _noop(p: float, msg: str) -> None:
    print(f"[{int(p * 100):3d}%] {msg}")


def extract_features(video: str, vtt: str | None, workdir: str, progress: Progress = _noop,
                     cache: Path | None = None) -> tuple[dict, list[transcript.Seg]]:
    """Everything measurable about the class. Optionally cached to disk (used by the evaluation script)."""
    if cache and cache.exists():
        d = json.loads(cache.read_text())
        segs = [transcript.Seg(**s) for s in d.pop("_segments")]
        return d, segs

    feats: dict = {}
    progress(0.05, "Reading video")
    dur = media.duration_s(video)
    feats["duration_min"] = round(dur / 60, 1)

    progress(0.10, "Measuring audio (speech activity, silences, loudness)")
    feats["audio_stats"] = media.audio_stats(video)

    progress(0.25, "Building transcript")
    if vtt:
        segs = transcript.parse_vtt(Path(vtt).read_text(encoding="utf-8", errors="ignore"))
        feats["transcript_source"] = "uploaded VTT"
    elif gemini.has_key():
        audio = media.extract_audio(video, str(Path(workdir) / "audio.ogg"))
        progress(0.30, "Transcribing audio with Gemini (1-3 min for a 1-hour class)")
        try:
            segs = transcript.transcribe(audio)
            feats["transcript_source"] = "Gemini transcription"
        except Exception as e:
            segs = []
            feats["transcript_source"] = "none"
            feats["warnings"] = [f"Transcription unavailable: {e}"]
    else:
        segs = []
        feats["transcript_source"] = "none"
    feats["transcript_stats"] = transcript.stats(segs)

    progress(0.60, "Sampling frames and checking camera, face, background, screen content")
    frames = media.extract_frames(video, media.sample_times(dur), workdir)
    feats["vision"] = {}
    if frames and gemini.has_key():
        try:
            feats["vision"] = vision.analyze_frames(frames)
        except Exception as e:  # keep going without the visual check
            feats["warnings"] = feats.get("warnings", []) + [f"Frame analysis unavailable: {e}"]

    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({**feats, "_segments": [s.__dict__ for s in segs]}))
    return feats, segs


def heuristic_rating(feats: dict) -> str:
    """Fallback when the AI judge is unavailable: a simple rule on interaction rate and visuals."""
    ts, vs = feats.get("transcript_stats", {}), feats.get("vision", {}).get("summary", {})
    x = ts.get("tutor_student_exchanges_per_min", 0)
    score = 0 if x < 4 else 1 if x < 8 else 2 if x < 12 else 3
    if vs and (vs.get("tutor_face_visible_pct", 100) < 30 or vs.get("branded_background_pct_when_visible", 100) < 30):
        score = 0
    return ["Poor", "Average", "Good", "Excellent"][score]


def analyze(video: str, vtt: str | None = None, progress: Progress = _noop,
            exclude: set[str] = frozenset(), cache: Path | None = None) -> dict:
    workdir = tempfile.mkdtemp(prefix="classq_")
    try:
        feats, segs = extract_features(video, vtt, workdir, progress, cache)
        result = None
        if gemini.has_key() and segs:
            progress(0.80, "Assessing the class against the reviewer rubric")
            try:
                a = judge.assess(feats, transcript.render(segs), exclude)
                result = {"assessment": a.model_dump(), "mode": "ai"}
            except Exception as e:
                feats["warnings"] = feats.get("warnings", []) + [f"AI judge unavailable: {e}"]
        if result is None:
            result = {"assessment": {"rating": heuristic_rating(feats), "confidence": "low",
                                     "summary": "AI judge unavailable (see warnings); rating from measured "
                                                "interaction rate and visuals only.",
                                     "criteria": [], "strengths": [], "improvements": [], "red_flags": []},
                      "mode": "fallback"}
        result["features"] = feats
        progress(1.0, "Done")
        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)
