"""Local media processing with ffmpeg + numpy (nothing leaves the server here)."""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import numpy as np
import requests


def run(cmd: list[str]) -> bytes:
    return subprocess.run(cmd, check=True, capture_output=True).stdout


def duration_s(video: str) -> float:
    out = run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", video])
    return float(json.loads(out)["format"]["duration"])


# ---------- download from a link ----------
_DRIVE_ID = re.compile(r"(?:/d/|id=)([A-Za-z0-9_-]{20,})")


def download(url: str, dest_dir: str) -> str:
    """Download a recording from a Google Drive share link or a direct URL."""
    url = url.strip()
    m = _DRIVE_ID.search(url)
    if "drive.google.com" in url and m:
        url = f"https://drive.usercontent.google.com/download?id={m.group(1)}&export=download&confirm=t"
    dest = Path(dest_dir) / "input_video"
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        ctype = r.headers.get("content-type", "")
        if "text/html" in ctype:
            raise ValueError("The link returned a web page, not a video. For Google Drive, share the file as "
                             "'Anyone with the link' and paste the file link.")
        with open(dest, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return str(dest)


# ---------- audio ----------
def extract_audio(video: str, out_path: str) -> str:
    """Mono 16 kHz Opus audio: small (~7 MB/hour) and enough for speech understanding."""
    run(["ffmpeg", "-v", "error", "-y", "-i", video, "-vn", "-ac", "1", "-ar", "16000",
         "-c:a", "libopus", "-b:a", "24k", out_path])
    return out_path


def audio_stats(video: str) -> dict:
    """Speech activity, silences and loudness dynamics from raw PCM."""
    sr = 8000
    pcm = run(["ffmpeg", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", str(sr), "-f", "s16le", "-"])
    x = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    win = sr // 2  # 0.5 s windows
    n = len(x) // win
    if n == 0:
        return {}
    frames = x[: n * win].reshape(n, win)
    db = 20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9)
    # adaptive threshold: noise floor + 15 dB, at least -50 dBFS
    floor = np.percentile(db, 10)
    active = db > max(floor + 15, -50)
    # longest silent stretch
    longest = cur = 0
    for a in active:
        cur = 0 if a else cur + 1
        longest = max(longest, cur)
    # count silences longer than 20 s
    long_gaps, cur = 0, 0
    for a in list(active) + [True]:
        if not a:
            cur += 1
        else:
            if cur * 0.5 >= 20:
                long_gaps += 1
            cur = 0
    speech_db = db[active]
    return {
        "speech_activity_pct": round(100 * active.mean(), 1),
        "longest_silence_s": round(longest * 0.5, 1),
        "silences_over_20s": int(long_gaps),
        "loudness_variation_db": round(float(speech_db.std()) if len(speech_db) else 0.0, 1),
    }


# ---------- frames ----------
def sample_times(duration: float, n_intro: int = 4, n_body: int = 16) -> list[float]:
    """A few frames in the first 5 minutes (intro / camera / background), then evenly across the class."""
    intro_end = min(300.0, duration * 0.15)
    intro = [intro_end * (i + 1) / (n_intro + 1) for i in range(n_intro)]
    lo, hi = duration * 0.08, duration * 0.98
    body = [lo + (hi - lo) * i / (n_body - 1) for i in range(n_body)]
    return sorted(round(t, 1) for t in intro + body)


def extract_frames(video: str, times: list[float], out_dir: str, width: int = 768) -> list[tuple[float, str]]:
    out = []
    for i, t in enumerate(times):
        p = str(Path(out_dir) / f"frame_{i:02d}.jpg")
        try:
            run(["ffmpeg", "-v", "error", "-y", "-ss", str(t), "-i", video, "-frames:v", "1",
                 "-vf", f"scale={width}:-2", "-q:v", "4", p])
            if Path(p).exists():
                out.append((t, p))
        except subprocess.CalledProcessError:
            pass
    return out


def mmss(t: float) -> str:
    t = int(t)
    return f"{t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}" if t >= 3600 else f"{t // 60:02d}:{t % 60:02d}"
