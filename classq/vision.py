"""What happens on screen: Gemini looks at sampled frames; we aggregate the answers into percentages."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from google.genai import types
from pydantic import BaseModel

from . import gemini
from .media import mmss


class FrameObs(BaseModel):
    index: int
    layout: Literal["screen_share", "speaker_view", "gallery", "other"]
    tutor_video_visible: bool
    tutor_face_clearly_visible: bool
    branded_8x8_background: bool
    tutor_camera_off: bool
    content_on_screen: Literal["chessboard_or_puzzle", "video", "slides_or_other_app", "no_shared_content"]
    lighting_on_tutor: Literal["good", "dim", "not_visible"]
    note: str


class FrameReport(BaseModel):
    frames: list[FrameObs]


VISION_PROMPT = """You are reviewing frames sampled from a recorded online chess class for children run by the
company "8x8" (brand shown as "Eight Times Eight" with a checkered 8x8 logo).
The tutor usually appears in a small video tile (often top-right) while screen-sharing a chessboard, or full-screen
in speaker view. Children may also appear.
For EACH frame (index given before it), report:
- layout
- tutor_video_visible: is the TUTOR's (adult teacher's) live video tile visible?
- tutor_face_clearly_visible: can you clearly see the tutor's face (not hidden by a logo/background, not dark)?
- branded_8x8_background: is the tutor using the official Eight Times Eight / 8x8 branded virtual background?
- tutor_camera_off: does the tutor tile show only a name / black box (camera off)?
- content_on_screen
- lighting_on_tutor
- note: one short factual observation (max 15 words). Do not describe children's appearance."""


def analyze_frames(frames: list[tuple[float, str]]) -> dict:
    parts: list = [VISION_PROMPT]
    for i, (t, p) in enumerate(frames):
        parts.append(f"Frame index {i} at {mmss(t)}:")
        parts.append(types.Part.from_bytes(data=Path(p).read_bytes(), mime_type="image/jpeg"))
    rep: FrameReport = gemini.generate(parts, schema=FrameReport, temperature=0.0)
    obs = {o.index: o for o in rep.frames}
    rows = []
    for i, (t, _) in enumerate(frames):
        if i in obs:
            rows.append({"time": mmss(t), **obs[i].model_dump(exclude={"index"})})
    return {"frames": rows, "summary": summarize(rows)}


def summarize(rows: list[dict]) -> dict:
    n = len(rows) or 1
    tutor_vis = [r for r in rows if r["tutor_video_visible"]]
    nv = len(tutor_vis) or 1

    def pct(xs, key, base):
        return round(100 * sum(1 for r in xs if r[key]) / base)

    return {
        "frames_checked": len(rows),
        "tutor_video_visible_pct": round(100 * len(tutor_vis) / n),
        "tutor_face_visible_pct": pct(rows, "tutor_face_clearly_visible", n),
        "branded_background_pct_when_visible": pct(tutor_vis, "branded_8x8_background", nv),
        "tutor_camera_off_pct": pct(rows, "tutor_camera_off", n),
        "chessboard_on_screen_pct": round(100 * sum(r["content_on_screen"] == "chessboard_or_puzzle" for r in rows) / n),
        "video_on_screen_pct": round(100 * sum(r["content_on_screen"] == "video" for r in rows) / n),
        "dim_lighting_pct_when_visible": round(100 * sum(r["lighting_on_tutor"] == "dim" for r in tutor_vis) / nv),
    }
