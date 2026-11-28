---
title: Class Quality Assessor
emoji: ♟️
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# Class Quality Assessor (HUMANITI AI build challenge)

Rates a recorded online chess class for children as **Poor / Average / Good / Excellent** and explains why,
with timestamped, specific observations.

## How it works

```
recording (upload or link)
 ├─ ffmpeg + numpy (local) ─ audio: speech activity, long silences, loudness variation
 ├─ transcript ─ Zoom .vtt if provided, otherwise Gemini speech-to-text with Tutor/Student labels
 │     └─ local stats: tutor↔student exchanges/min, tutor talk share, students speaking,
 │        questions/min, praise, homework mentions, longest monologue
 ├─ 20 sampled frames ─ Gemini vision: tutor video/face visible, camera off,
 │     official 8x8 branded background, what is on screen, lighting
 └─ Gemini judge ─ scores an 8-item rubric (derived from the company's reviewer notes) with evidence,
       calibrated with anonymised reviewer notes + measurements of the labelled samples
       → rating, confidence, strengths, improvements, red flags
```

Rubric: opening & rapport · new-joiner introductions · individual engagement · teaching clarity ·
practice & puzzles · energy & warmth · homework & closing · camera & presentation.

If no API key is configured the app still runs, with a simple rule-based rating from measured signals.

## Run locally

Requirements: Python 3.11, ffmpeg.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key" > .env      # free key: https://aistudio.google.com/apikey
python app.py                               # http://127.0.0.1:7860
```

Optional: `GEMINI_MODELS` (comma-separated fallback list, default: several Gemini Flash models, tried in order).

## Evaluate on the sample classes

Place the (confidential, git-ignored) samples as `data/videos/<id>.mp4`, `data/transcripts/<id>.vtt`
and list them in `data/manifest.csv` (`id,label,...`), then:

```bash
python scripts/evaluate.py features    # measure every sample (cached in runs/)
python scripts/evaluate.py calibrate   # write classq/calibration.json
python scripts/evaluate.py judge       # leave-one-out: each class's own note/row is hidden from the judge
```

## Project layout

| File | Purpose |
|---|---|
| `app.py` | Gradio interface |
| `classq/media.py` | ffmpeg: duration, audio stats, frame sampling, link download |
| `classq/transcript.py` | VTT parsing, Gemini transcription, interaction statistics |
| `classq/vision.py` | Frame analysis with Gemini, aggregated to percentages |
| `classq/judge.py` | Rubric-based assessment with structured (Pydantic) output |
| `classq/reference.py` | Anonymised reviewer notes and rubric |
| `classq/calibration.json` | Measurements of labelled samples (numbers only) |
| `scripts/evaluate.py` | Feature extraction, calibration, leave-one-out evaluation |

## Data handling

- Recordings are never committed or published; uploads are processed in a temp folder and deleted.
- Files uploaded to Gemini are deleted right after use. Most measurement runs locally.
- Reviewer notes are stored without tutor names. No secrets in the repo; the API key comes from the environment.
