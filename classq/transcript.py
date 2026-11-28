"""Transcript: parse Zoom VTT or transcribe audio with Gemini, then compute interaction statistics."""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from . import gemini
from .media import mmss


@dataclass
class Seg:
    start: float
    end: float
    speaker: str
    role: str  # tutor | student | media
    text: str


def _ts(s: str) -> float:
    h, m, r = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(r)


def _is_media(name: str) -> bool:
    return name.lower().startswith("audio shared") or name.lower() in {"media", "video"}


def parse_vtt(text: str) -> list[Seg]:
    cues = re.findall(r"(\d+:\d+:\d+\.\d+) --> (\d+:\d+:\d+\.\d+)[^\n]*\n(.+?)(?:\n\s*\n|\Z)", text, re.S)
    raw = []
    for a, b, body in cues:
        body = body.replace("\n", " ").strip()
        m = re.match(r"([^:]{1,40}):\s*(.*)", body)
        spk, txt = (m.group(1).strip(), m.group(2)) if m else ("Unknown", body)
        raw.append((_ts(a), _ts(b), spk, txt))
    # the tutor is the real (non-media) speaker with the most words
    words = Counter()
    for _, _, s, t in raw:
        if not _is_media(s):
            words[s] += len(t.split())
    tutor = words.most_common(1)[0][0] if words else ""
    return [Seg(a, b, s, "media" if _is_media(s) else ("tutor" if s == tutor else "student"), t)
            for a, b, s, t in raw]


# ---------- Gemini transcription (used when no VTT is supplied) ----------
class _Line(BaseModel):
    start: str  # "MM:SS" or "H:MM:SS"
    speaker: Literal["Tutor", "Student", "Media"]
    student_name: str = ""
    text: str


class _Transcript(BaseModel):
    lines: list[_Line]


TRANSCRIBE_PROMPT = """This is the audio of an online chess class for children (company: 8x8 / Eight Times Eight).
Transcribe it in English (translate briefly if another language is spoken).
For each utterance give: start time (MM:SS or H:MM:SS), speaker = Tutor (the teacher, the adult who leads),
Student (a child), or Media (audio from a played video), the student's name if it can be inferred, and the text.
Keep short utterances short; do not merge different speakers. Skip long silences."""


def _parse_clock(s: str) -> float:
    parts = [float(p) for p in re.findall(r"\d+(?:\.\d+)?", s)]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


def transcribe(audio_path: str) -> list[Seg]:
    f = gemini.upload(audio_path, "audio/ogg")
    try:
        out: _Transcript = gemini.generate([f, TRANSCRIBE_PROMPT], schema=_Transcript, temperature=0.0)
    finally:
        gemini.delete(f)
    segs = []
    for i, ln in enumerate(out.lines):
        start = _parse_clock(ln.start)
        nxt = _parse_clock(out.lines[i + 1].start) if i + 1 < len(out.lines) else start + 5
        end = start + max(1.0, min(nxt - start, 3 + 0.4 * len(ln.text.split())))
        role = ln.speaker.lower()
        name = "Tutor" if role == "tutor" else ("Media" if role == "media" else (ln.student_name or "Student"))
        segs.append(Seg(start, end, name, role, ln.text))
    return segs


# ---------- statistics ----------
HOMEWORK = re.compile(r"home ?work|\bHW\b|assignment|practice at home", re.I)
PRAISE = re.compile(r"good job|well done|excellent|great|very good|awesome|super|brilliant|perfect", re.I)


def stats(segs: list[Seg]) -> dict:
    if not segs:
        return {}
    start, end = segs[0].start, segs[-1].end
    dur_min = max((end - start) / 60, 1)
    talk = Counter()
    for s in segs:
        talk[s.role] += s.end - s.start
    total = sum(talk.values()) or 1
    people = [s for s in segs if s.role != "media"]
    switches = sum(1 for a, b in zip(people, people[1:]) if (a.role == "tutor") != (b.role == "tutor"))
    students = Counter(s.speaker for s in segs if s.role == "student")
    real_students = [n for n, c in students.items() if c >= 3 and n not in {"Student", "Unknown"}]
    tutor_text = " ".join(s.text for s in segs if s.role == "tutor")
    tutor_qs = tutor_text.count("?")
    # longest stretch where only the tutor speaks
    longest, run_start = 0.0, None
    for s in people:
        if s.role == "tutor":
            run_start = s.start if run_start is None else run_start
            longest = max(longest, s.end - run_start)
        else:
            run_start = None
    first_student = next((s.start for s in segs if s.role == "student"), None)
    return {
        "speech_minutes": round(total / 60, 1),
        "tutor_talk_share_pct": round(100 * talk["tutor"] / total, 1),
        "student_talk_share_pct": round(100 * talk["student"] / total, 1),
        "media_talk_share_pct": round(100 * talk["media"] / total, 1),
        "tutor_student_exchanges_per_min": round(switches / dur_min, 1),
        "distinct_students_speaking": len(real_students) if real_students else (1 if students else 0),
        "student_turns": sum(students.values()),
        "tutor_questions_per_min": round(tutor_qs / dur_min, 2),
        "praise_phrases": len(PRAISE.findall(tutor_text)),
        "homework_mentions": len(HOMEWORK.findall(tutor_text)),
        "longest_tutor_monologue_min": round(longest / 60, 1),
        "first_student_reply_at": mmss(first_student) if first_student is not None else "never",
    }


def render(segs: list[Seg], max_chars: int = 120_000) -> str:
    """Compact transcript text for the LLM, tagged with roles."""
    lines = [f"[{mmss(s.start)}] {s.role.upper()} ({s.speaker}): {s.text}" for s in segs]
    txt = "\n".join(lines)
    if len(txt) > max_chars:  # keep beginning and end (intro/closing matter), trim the middle
        half = max_chars // 2
        txt = txt[:half] + "\n...[middle of transcript trimmed]...\n" + txt[-half:]
    return txt
