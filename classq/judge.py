"""The final assessment: Gemini weighs measured signals + transcript against the reviewers' rubric."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from . import gemini
from .reference import REVIEWER_NOTES, RUBRIC

CALIBRATION_FILE = Path(__file__).with_name("calibration.json")

Rating = Literal["Poor", "Average", "Good", "Excellent"]


class Criterion(BaseModel):
    key: str
    score: int = Field(description="0 = missing/poor, 1 = weak, 2 = adequate, 3 = strong")
    evidence: str = Field(description="Specific observation with timestamps or numbers, max 40 words")


class Assessment(BaseModel):
    rating: Rating
    confidence: Literal["low", "medium", "high"]
    summary: str = Field(description="2-3 sentences explaining the rating")
    criteria: list[Criterion]
    strengths: list[str]
    improvements: list[str] = Field(description="Concrete, actionable coaching points for the tutor")
    red_flags: list[str] = Field(description="Serious issues (camera off, face hidden, no branded background, "
                                             "no rapport). Empty if none.")


SYSTEM = """You are a senior quality reviewer at 8x8 (Eight Times Eight), an online chess academy for children.
You rate recorded classes as Poor, Average, Good or Excellent the way the company's human reviewers do.
Base every statement on the evidence provided (measurements, frame observations, transcript). Quote timestamps.
Be specific: never write generic praise like "good class". If evidence is missing for a criterion, say so and
score conservatively. Measurements from automatic tools can be noisy; use them together with the transcript."""


def load_calibration(exclude: set[str] = frozenset()) -> list[dict]:
    if not CALIBRATION_FILE.exists():
        return []
    rows = json.loads(CALIBRATION_FILE.read_text())
    return [r for r in rows if r["id"] not in exclude]


def build_prompt(features: dict, transcript_text: str, exclude: set[str] = frozenset()) -> str:
    rubric = "\n".join(f"- {k}: {d}" for k, d in RUBRIC)
    notes = "\n".join(f"- [{lab}] {note}" for cid, (lab, note) in REVIEWER_NOTES.items() if cid not in exclude)
    calib = load_calibration(exclude)
    calib_txt = "\n".join(json.dumps(r, separators=(",", ":")) for r in calib) or "(not available)"
    frames = features.get("vision", {}).get("frames", [])
    frame_lines = "\n".join(
        f"{f['time']}: layout={f['layout']} tutor_visible={f['tutor_video_visible']} "
        f"face={f['tutor_face_clearly_visible']} branded_bg={f['branded_8x8_background']} "
        f"cam_off={f['tutor_camera_off']} content={f['content_on_screen']} light={f['lighting_on_tutor']} "
        f"| {f['note']}" for f in frames) or "(no frame analysis)"
    return f"""## Rubric (what the company's reviewers look for)
{rubric}

## Example reviewer notes from other classes, with their ratings
{notes}

## Measurements of labelled sample classes (for calibration; same tools as below)
{calib_txt}

## THIS CLASS — measurements
Duration: {features.get('duration_min')} min
Transcript statistics: {json.dumps(features.get('transcript_stats', {}))}
Audio statistics: {json.dumps(features.get('audio_stats', {}))}
Visual summary: {json.dumps(features.get('vision', {}).get('summary', {}))}

## THIS CLASS — frame-by-frame observations
{frame_lines}

## THIS CLASS — transcript (roles: TUTOR / STUDENT / MEDIA)
{transcript_text}

## Task
Score each rubric criterion (keys exactly: {', '.join(k for k, _ in RUBRIC)}) from 0-3 with specific evidence,
then give the overall rating.

Calibration guidance (learned from comparing earlier predictions with the reviewers' labels):
- Ratings are relative to this company's tutors. Almost every class has something to improve; do not rate
  down for one weak criterion. Decide on the overall picture.
- Poor is for clearly serious problems: no official branded background, tutor face hidden or camera off for most
  of the class, OR flat/unhappy communication with no rapport across the whole class. The company treats a
  missing branded background (branded-background ~0%) as a quality issue on its own -> Poor.
- Frame metrics are noisy. During screen share the tutor tile is small, so face-visible is only ~20-30% even in
  Excellent classes. Judge visual metrics RELATIVE to the calibration rows, not as absolute numbers.
- When a teaching video is played (high MEDIA share), fewer tutor-student exchanges is expected, not a failure.
- Excellent: every child engaged individually by name, frequent back-and-forth, warmth and praise, puzzles.
  Good: solid teaching and engagement with one or two gaps (e.g. homework, warmth, conclusion).
  Average: content is fine but engagement, energy, clarity or homework are noticeably lacking.
Compare this class's measurements with the calibration rows of each label before deciding."""


def assess(features: dict, transcript_text: str, exclude: set[str] = frozenset()) -> Assessment:
    prompt = build_prompt(features, transcript_text, exclude)
    return gemini.generate(prompt, schema=Assessment, temperature=0.1, system=SYSTEM)
