"""Evaluate on the labelled sample classes with leave-one-out.

For each class, its own reviewer note and its own calibration row are hidden from the judge,
so the model cannot copy the answer.

Usage:
  python scripts/evaluate.py features      # extract + cache features for all samples (parallel)
  python scripts/evaluate.py calibrate     # write classq/calibration.json from cached features
  python scripts/evaluate.py judge         # leave-one-out assessment + accuracy
Expects local (git-ignored) data: data/manifest.csv, data/videos/<id>.mp4, data/transcripts/<id>.vtt
"""
from __future__ import annotations

import csv
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
dotenv.load_dotenv()

from classq import judge, pipeline, transcript  # noqa: E402

DATA = Path("data")
RUNS = Path("runs")
LEVELS = ["Poor", "Average", "Good", "Excellent"]


def samples():
    with open(DATA / "manifest.csv") as f:
        return list(csv.DictReader(f))


def feature_cache(cid: str) -> Path:
    return RUNS / "features" / f"{cid}.json"


def cmd_features(use_vtt: bool = True):
    def one(row):
        cid = row["id"]
        vtt = str(DATA / "transcripts" / f"{cid}.vtt") if use_vtt else None
        try:
            pipeline.extract_features(str(DATA / "videos" / f"{cid}.mp4"), vtt, str(RUNS / "tmp"),
                                      progress=lambda p, m: None, cache=feature_cache(cid))
            return cid, "ok"
        except Exception as e:  # keep going on other samples
            return cid, f"FAILED: {e}"

    (RUNS / "tmp").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(3) as ex:
        for cid, status in ex.map(one, samples()):
            print(cid, status, flush=True)


def cmd_calibrate():
    rows = []
    for row in samples():
        if row["label"] not in LEVELS or not feature_cache(row["id"]).exists():
            continue
        f = json.loads(feature_cache(row["id"]).read_text())
        ts, au, vs = f["transcript_stats"], f["audio_stats"], f.get("vision", {}).get("summary", {})
        rows.append({
            "id": row["id"], "label": row["label"], "duration_min": f["duration_min"],
            "exchanges_per_min": ts.get("tutor_student_exchanges_per_min"),
            "tutor_talk_pct": ts.get("tutor_talk_share_pct"),
            "students_speaking": ts.get("distinct_students_speaking"),
            "tutor_questions_per_min": ts.get("tutor_questions_per_min"),
            "praise": ts.get("praise_phrases"), "homework_mentions": ts.get("homework_mentions"),
            "speech_activity_pct": au.get("speech_activity_pct"),
            "loudness_var_db": au.get("loudness_variation_db"),
            "tutor_face_visible_pct": vs.get("tutor_face_visible_pct"),
            "branded_bg_pct": vs.get("branded_background_pct_when_visible"),
            "camera_off_pct": vs.get("tutor_camera_off_pct"),
        })
    judge.CALIBRATION_FILE.write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(r)


def cmd_judge():
    def one(row):
        cid, label = row["id"], row["label"]
        f = json.loads(feature_cache(cid).read_text())
        segs = [transcript.Seg(**s) for s in f.pop("_segments")]
        a = judge.assess(f, transcript.render(segs), exclude={cid})
        off = abs(LEVELS.index(a.rating) - LEVELS.index(label))
        print(f"{cid:16} truth={label:9} pred={a.rating:9} {'OK' if off == 0 else f'off by {off}'}", flush=True)
        return {"id": cid, "truth": label, "pred": a.rating, "off_by": off,
                "confidence": a.confidence, "assessment": a.model_dump()}

    with ThreadPoolExecutor(2) as ex:
        results = list(ex.map(one, [r for r in samples() if r["label"] in LEVELS]))
    n = len(results)
    exact = sum(r["off_by"] == 0 for r in results)
    within1 = sum(r["off_by"] <= 1 for r in results)
    print(f"\nExact: {exact}/{n}   Within one level: {within1}/{n}")
    (RUNS / "eval.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    {"features": cmd_features, "calibrate": cmd_calibrate, "judge": cmd_judge}[sys.argv[1]]()
