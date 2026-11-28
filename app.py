"""Gradio app: upload a class recording (or paste a link) and get a quality assessment."""
from __future__ import annotations

import html
import shutil
import tempfile

import dotenv
import gradio as gr

dotenv.load_dotenv()

from classq import media, pipeline  # noqa: E402
from classq.reference import RUBRIC  # noqa: E402

COLORS = {"Excellent": "#1a7f37", "Good": "#2f6fdb", "Average": "#b7791f", "Poor": "#c62828"}
LABELS = {
    "opening_rapport": "Opening & rapport", "new_joiner_intros": "New joiner introductions",
    "individual_engagement": "Individual engagement", "teaching_clarity": "Teaching clarity",
    "practice_puzzles": "Practice & puzzles", "energy_warmth": "Energy & warmth",
    "homework_closing": "Homework & closing", "camera_presentation": "Camera & presentation",
}


def _esc(s) -> str:
    return html.escape(str(s))


def render(result: dict) -> str:
    a, f = result["assessment"], result["features"]
    color = COLORS.get(a["rating"], "#555")
    out = [f"""<div style="border:2px solid {color};border-radius:12px;padding:16px;margin-bottom:12px">
<div style="font-size:14px;opacity:.7">Overall quality</div>
<div style="font-size:34px;font-weight:700;color:{color}">{_esc(a['rating'])}</div>
<div style="font-size:13px;opacity:.7">confidence: {_esc(a['confidence'])} · mode: {_esc(result['mode'])} ·
transcript: {_esc(f.get('transcript_source'))} · duration: {_esc(f.get('duration_min'))} min</div>
<p style="margin-top:10px">{_esc(a['summary'])}</p></div>"""]

    for w in f.get("warnings", []):
        out.append(f"<p style='color:#b7791f'>⚠️ {_esc(w)[:300]}</p>")
    if a.get("red_flags"):
        out.append("<h3>🚩 Red flags</h3><ul>" + "".join(f"<li>{_esc(x)}</li>" for x in a["red_flags"]) + "</ul>")

    if a.get("criteria"):
        rows = "".join(
            f"<tr><td><b>{_esc(LABELS.get(c['key'], c['key']))}</b></td>"
            f"<td style='white-space:nowrap'>{'●' * c['score']}{'○' * (3 - c['score'])}</td>"
            f"<td>{_esc(c['evidence'])}</td></tr>" for c in a["criteria"])
        out.append("<h3>Rubric</h3><table style='width:100%;border-collapse:collapse' border='1' cellpadding='6'>"
                   "<tr><th>Criterion</th><th>Score</th><th>Evidence</th></tr>" + rows + "</table>")

    for title, key in (("✅ Strengths", "strengths"), ("🛠 What to improve", "improvements")):
        if a.get(key):
            out.append(f"<h3>{title}</h3><ul>" + "".join(f"<li>{_esc(x)}</li>" for x in a[key]) + "</ul>")
    return "\n".join(out)


def measurements(result: dict) -> dict:
    f = result["features"]
    return {"transcript": f.get("transcript_stats"), "audio": f.get("audio_stats"),
            "visual": f.get("vision", {}).get("summary"), "frames": f.get("vision", {}).get("frames")}


def run(video_file, link, vtt_file, progress=gr.Progress()):
    tmp = tempfile.mkdtemp(prefix="upload_")
    try:
        if video_file:
            video = video_file
        elif link and link.strip():
            progress(0.02, desc="Downloading recording from link")
            video = media.download(link, tmp)
        else:
            raise gr.Error("Please upload a recording or paste a link.")
        result = pipeline.analyze(video, vtt_file, progress=lambda p, m: progress(p, desc=m))
        return render(result), measurements(result)
    except gr.Error:
        raise
    except Exception as e:
        raise gr.Error(f"Could not analyse this recording: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


with gr.Blocks(title="Class Quality Assessor") as demo:
    gr.Markdown("# 8x8 Class Quality Assessor\n"
                "Upload a recorded online class (or paste a Google Drive / direct link). The app listens to the "
                "class, looks at sampled frames and rates it **Poor / Average / Good / Excellent** against the "
                "criteria 8x8 reviewers use. A 1-hour class takes about 2–4 minutes.\n\n"
                "*Recordings are processed temporarily and deleted after analysis.*")
    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="Class recording (mp4)", sources=["upload"])
            link_in = gr.Textbox(label="…or a link (Google Drive 'anyone with the link', or direct URL)")
            vtt_in = gr.File(label="Optional: Zoom transcript (.vtt) — faster and more accurate speaker labels",
                             file_types=[".vtt"], type="filepath")
            btn = gr.Button("Assess class", variant="primary")
            with gr.Accordion("What is checked", open=False):
                gr.Markdown("\n".join(f"- **{LABELS[k]}** — {d}" for k, d in RUBRIC))
        with gr.Column(scale=2):
            report = gr.HTML()
            with gr.Accordion("Raw measurements", open=False):
                raw = gr.JSON()
    btn.click(run, [video_in, link_in, vtt_in], [report, raw])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=2).launch(max_file_size="1gb")
