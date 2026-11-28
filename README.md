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

Requirements: Python 3.11, ffmpeg (`packages.txt` installs it on Streamlit Cloud).

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "GEMINI_API_KEY=your-key" > .env      # free key: https://aistudio.google.com/apikey
streamlit run streamlit_app.py              # http://localhost:8501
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

## Results on the 10 labelled samples (leave-one-out)

| Version | Exact | Within one level | Note |
|---|---|---|---|
| v1 rubric prompt | 5/10 | 8/10 | all 4 Poor caught, but every error was too harsh |
| v2 + calibration guidance | 4/10 | 9/10 | bias removed; then added the branded-background rule |

Both runs mostly used `gemini-3.5-flash-lite` because of free-tier quota limits. With 10 samples, one class
changes accuracy by 10 points, so tuning stopped here to avoid overfitting.

## Project layout

| File | Purpose |
|---|---|
| `streamlit_app.py` | Streamlit interface |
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
