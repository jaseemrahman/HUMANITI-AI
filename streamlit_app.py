"""Streamlit app: upload a class recording (or paste a link) and get a quality assessment."""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import dotenv
import streamlit as st

dotenv.load_dotenv(Path(__file__).with_name(".env"))
try:  # Streamlit Cloud secrets -> environment
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass

from classq import media, pipeline  # noqa: E402
from classq.reference import RUBRIC  # noqa: E402

COLORS = {"Excellent": "#1a7f37", "Good": "#2f6fdb", "Average": "#b7791f", "Poor": "#c62828"}
LABELS = {
    "opening_rapport": "Opening & rapport", "new_joiner_intros": "New joiner introductions",
    "individual_engagement": "Individual engagement", "teaching_clarity": "Teaching clarity",
    "practice_puzzles": "Practice & puzzles", "energy_warmth": "Energy & warmth",
    "homework_closing": "Homework & closing", "camera_presentation": "Camera & presentation",
}

st.set_page_config(page_title="Class Quality Assessor", page_icon="♟️", layout="wide")
st.title("♟️ 8x8 Class Quality Assessor")
st.write("Upload a recorded online class (or paste a link). The app listens to the class, looks at sampled "
         "frames and rates it **Poor / Average / Good / Excellent** against the criteria 8x8 reviewers use. "
         "A 1-hour class takes about 2–4 minutes.")
st.caption("Recordings are processed temporarily and deleted after analysis.")

with st.sidebar:
    st.header("What is checked")
    for k, d in RUBRIC:
        st.markdown(f"**{LABELS[k]}** — {d}")

c1, c2 = st.columns(2)
with c1:
    up = st.file_uploader("Class recording", type=["mp4", "mov", "mkv", "webm", "m4a", "mp3"])
with c2:
    link = st.text_input("…or a link (Google Drive 'anyone with the link', or a direct URL)")
    vtt = st.file_uploader("Optional: Zoom transcript (.vtt) — faster, exact speaker labels", type=["vtt"])

if st.button("Assess class", type="primary"):
    if not up and not link.strip():
        st.error("Please upload a recording or paste a link.")
        st.stop()
    tmp = tempfile.mkdtemp(prefix="upload_")
    bar = st.progress(0.0, text="Starting")
    try:
        if up:
            video = str(Path(tmp) / ("input" + Path(up.name).suffix))
            with open(video, "wb") as f:
                shutil.copyfileobj(up, f, 1 << 20)
        else:
            bar.progress(0.02, text="Downloading recording from link")
            video = media.download(link, tmp)
        vtt_path = None
        if vtt:
            vtt_path = str(Path(tmp) / "transcript.vtt")
            Path(vtt_path).write_bytes(vtt.getvalue())
        result = pipeline.analyze(video, vtt_path, progress=lambda p, m: bar.progress(min(p, 1.0), text=m))
        st.session_state["result"] = result
    except Exception as e:
        st.error(f"Could not analyse this recording: {e}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        bar.empty()

result = st.session_state.get("result")
if result:
    a, f = result["assessment"], result["features"]
    color = COLORS.get(a["rating"], "#555")
    st.markdown(
        f"<div style='border:2px solid {color};border-radius:12px;padding:16px'>"
        f"<div style='opacity:.7'>Overall quality</div>"
        f"<div style='font-size:38px;font-weight:700;color:{color}'>{a['rating']}</div>"
        f"<div style='opacity:.7;font-size:13px'>confidence: {a['confidence']} · mode: {result['mode']} · "
        f"transcript: {f.get('transcript_source')} · duration: {f.get('duration_min')} min</div></div>",
        unsafe_allow_html=True)
    st.write("")
    st.write(a["summary"])
    for w in f.get("warnings", []):
        st.warning(w[:300])
    if a.get("red_flags"):
        st.subheader("🚩 Red flags")
        for x in a["red_flags"]:
            st.markdown(f"- {x}")
    if a.get("criteria"):
        st.subheader("Rubric")
        st.dataframe(
            [{"Criterion": LABELS.get(c["key"], c["key"]), "Score": "●" * c["score"] + "○" * (3 - c["score"]),
              "Evidence": c["evidence"]} for c in a["criteria"]],
            hide_index=True, use_container_width=True)
    s1, s2 = st.columns(2)
    with s1:
        if a.get("strengths"):
            st.subheader("✅ Strengths")
            for x in a["strengths"]:
                st.markdown(f"- {x}")
    with s2:
        if a.get("improvements"):
            st.subheader("🛠 What to improve")
            for x in a["improvements"]:
                st.markdown(f"- {x}")
    with st.expander("Raw measurements"):
        st.json({"transcript": f.get("transcript_stats"), "audio": f.get("audio_stats"),
                 "visual": f.get("vision", {}).get("summary"), "frames": f.get("vision", {}).get("frames")})
