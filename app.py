# /mnt/data/app.py
import streamlit as st
import pandas as pd
import sounddevice as sd
import wavio
import os
import random
import datetime
import time
from sklearn.metrics.pairwise import cosine_similarity
import whisper
from sentence_transformers import SentenceTransformer
import numpy as np
from src import config

# -------------------------
# Page / Theme tweaks
# -------------------------
st.set_page_config(page_title="TECHNICAL ORAL EVALUATOR", page_icon="🎤", layout="wide")

# unified CSS (keeps styling similar to screenshot)
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    :root{
      --bg: #071422;
      --card: #0b1a2b;
      --accent: #14a3ff;
      --muted: #8fa3bd;
      --text: #dce7f7;
      --panel: #0c1c31;
    }
    .main .block-container {
      padding: 22px 48px !important;
      background: radial-gradient(circle at 10% 10%, rgba(20,60,120,0.12) 0%, rgba(10,20,40,0.72) 45%, #071422 100%) !important;
      min-height: 100vh;
    }
    html, body, .main * { font-family: 'Inter', sans-serif !important; color: var(--text) !important; }
    .app-card { background: linear-gradient(180deg, #0f1f33, #0b192b) !important; padding: 24px; border-radius: 14px; box-shadow: 0 12px 40px rgba(0,0,0,0.55); border: 1px solid rgba(255,255,255,0.03); }
    .app-headline { font-size: 22px; font-weight: 700; color: #f2f7ff; margin-bottom: 4px; }
    .app-sub { font-size: 14px; color: #9eb5ce; margin-top: -4px; margin-bottom: 12px; }
    .question-text { background: rgba(255,255,255,0.02); padding: 14px; border-radius: 12px; font-size: 20px; font-weight: 700; }
    .big-score { font-size: 64px; font-weight: 800; color: #fff; text-shadow: 0 0 18px rgba(20,160,255,0.25); }
    .score-label { color: var(--muted); font-size: 14px; }
    .muted-label { color: var(--muted); font-size: 14px; }
    .badge {
      display:inline-block;
      padding:6px 10px;
      border-radius:12px;
      font-size:13px;
      margin-right:8px;
      background: rgba(255,255,255,0.03);
      color: #eaf4ff;
      border: 1px solid rgba(255,255,255,0.03);
    }
    .badge-strong { background: rgba(20,163,255,0.14); border: 1px solid rgba(20,163,255,0.25); }
    textarea, .stTextArea > div > textarea { background-color: var(--panel) !important; color: var(--text) !important; border-radius: 10px !important; border: 1px solid #24344d !important; padding: 12px !important; }
    audio { width: 100% !important; border-radius: 28px !important; margin-top: 12px !important; margin-bottom: 12px !important; }
    div[class^="stButton"] > button { background: #14a3ff !important; color: white !important; border-radius: 8px !important; padding:8px 16px !important; font-weight:700 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# -------------------------
# Settings
# -------------------------
SAMPLE_RATE = 16000
RECORD_SECONDS = 15
SCALE_TO = 10.0

# -------------------------
# Load models (Whisper + SBERT)
# -------------------------
@st.cache_resource
def load_models():
    asr_model = whisper.load_model("base")
    sbert = SentenceTransformer("all-MiniLM-L6-v2")
    return asr_model, sbert

asr_model, sbert = load_models()

# -------------------------
# Helpers
# -------------------------
def compute_asr_confidence_from_whisper_result(result):
    """
    Try to compute a simple ASR confidence proxy from Whisper result.
    Uses mean of segment avg_logprob if available, and maps to 0..1.
    Falls back to None if not available.
    """
    try:
        segments = result.get("segments", None)
        if not segments:
            return None
        avg_logprobs = []
        for seg in segments:
            # some whisper versions provide 'avg_logprob' per segment
            if "avg_logprob" in seg:
                avg_logprobs.append(seg["avg_logprob"])
        if not avg_logprobs:
            # fallback: use 'no_speech_prob' if present (lower is better)
            ns_probs = [seg.get("no_speech_prob", None) for seg in segments]
            ns_probs = [p for p in ns_probs if p is not None]
            if ns_probs:
                no_speech = float(np.mean(ns_probs))
                # interpret as confidence = 1 - no_speech_prob
                return round(max(0.0, min(1.0, 1.0 - no_speech)), 3)
            return None
        mean_logprob = float(np.mean(avg_logprobs))
        # typical avg_logprob for Whisper is negative; map [-12..0] -> [0..1]
        # clamp and scale
        scaled = (mean_logprob + 12.0) / 12.0
        scaled = max(0.0, min(1.0, scaled))
        return round(scaled, 3)
    except Exception:
        return None

def format_badge(label, value, strong=False):
    v = f"{value}" if value is not None else "N/A"
    cls = "badge badge-strong" if strong else "badge"
    return f"<span class='{cls}'><strong>{label}:</strong> {v}</span>"

def compute_semantic_similarity(ref_text, ans_text):
    # simple SBERT embedding + cosine_similarity
    emb_ref = sbert.encode([ref_text], convert_to_numpy=True)
    emb_ans = sbert.encode([ans_text], convert_to_numpy=True)
    sim = cosine_similarity(emb_ref, emb_ans)[0][0]
    return float(sim)

# -------------------------
# UI Header
# -------------------------
header_cols = st.columns([1, 5])
with header_cols[0]:
    logo_path = "/mnt/data/a1.png"
    if os.path.exists(logo_path):
        st.image(logo_path, width=220)
    else:
        st.markdown(
            """
            <div style='width:140px;height:140px;background:rgba(255,255,255,0.03);border-radius:12px;display:flex;align-items:center;justify-content:center;border:1px solid rgba(255,255,255,0.05)'>
            <svg width="64" height="64" viewBox="0 0 24 24" fill="#14a3ff" xmlns="http://www.w3.org/2000/svg"><path d="M12 14a3 3 0 0 0 3-3V5a3 3 0 0 0-6 0v6a3 3 0 0 0 3 3Zm5-3a5 5 0 0 1-10 0H5a7 7 0 0 0 14 0h-2Z"/></svg>
            </div>
            """,
            unsafe_allow_html=True,
        )
with header_cols[1]:
    st.markdown('<div class="app-headline">TECHNICAL ORAL EVALUATOR</div>', unsafe_allow_html=True)

st.write("")  # spacer

# -------------------------
# Load dataset
# -------------------------
try:
    df = pd.read_csv(config.DATA_CSV, encoding="latin1")
    df.columns = df.columns.str.strip().str.lower()
except Exception as e:
    st.error(f"❌ Error reading dataset: {e}")
    st.stop()

if "question" not in df.columns or "answer" not in df.columns:
    st.error("❌ Dataset must contain 'question' and 'answer' columns.")
    st.stop()

questions = df["question"].dropna().tolist()

# -------------------------
# Question selection
# -------------------------
if "current_question" not in st.session_state:
    st.session_state.current_question = random.choice(questions)

# main card
st.markdown('<div class="app-card">', unsafe_allow_html=True)

# question + next button row
q_col, ctl_col = st.columns([5, 1])
with q_col:
    st.markdown('<div class="muted-label">Q</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="question-text">{st.session_state.current_question}</div>', unsafe_allow_html=True)
    ref_row = df[df["question"] == st.session_state.current_question].iloc[0]
    reference_answer = str(ref_row["answer"])
    with st.expander("📘 View Reference Answer (optional)"):
        st.write(reference_answer)
with ctl_col:
    if st.button("🔄 Next Question"):
        st.session_state.current_question = random.choice(questions)
        st.rerun()

st.write("")  # spacer

# main two-column layout (score left, controls right)
left, right = st.columns([1.2, 3.8])

# LEFT: Final Score block
with left:
    st.markdown('<div style="padding:10px">', unsafe_allow_html=True)
    st.markdown('<div class="score-label">Final Score</div>', unsafe_allow_html=True)
    if "last_score" not in st.session_state:
        st.session_state.last_score = None
        st.session_state.last_sim = None
        st.session_state.last_asr_conf = None
        st.session_state.last_transcript = ""
        st.session_state.last_audio = None

    if st.session_state.last_score is None:
        st.markdown('<div class="big-score">--</div>', unsafe_allow_html=True)
        st.markdown('<div class="muted-label">Needs improvement</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="big-score">{st.session_state.last_score}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="muted-label">Semantic: {st.session_state.last_sim:.3f}</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# RIGHT: recording, audio, transcript, badges, best reference
with right:
    # recorder helper
    def record_audio(duration=RECORD_SECONDS, samplerate=SAMPLE_RATE):
        os.makedirs("outputs/audio_records", exist_ok=True)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_question = (
            st.session_state.current_question[:40]
            .replace(" ", "_")
            .replace("/", "_")
            .replace("\\", "_")
            .replace("?", "")
            .replace(":", "")
            .replace("*", "")
            .replace('"', "")
            .replace("<", "")
            .replace(">", "")
            .replace("|", "")
        )
        filename = f"outputs/audio_records/{safe_question}_{timestamp}.wav"
        st.info(f"🎙️ Recording for {duration}s... please speak clearly.")
        audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype='float32')
        progress = st.progress(0)
        for sec in range(duration):
            time.sleep(1)
            progress.progress((sec + 1) / duration)
        sd.wait()
        progress.empty()
        wavio.write(filename, audio, samplerate, sampwidth=2)
        st.success(f"✅ Audio saved as: {filename}")
        return filename

    # Record button
    if st.button(f"Record ({RECORD_SECONDS}s)"):
        audio_path = record_audio()
        # play audio
        st.audio(audio_path, format="audio/wav")

        # Transcribe
        st.info("🔍 Transcribing your answer...")
        result = asr_model.transcribe(
            audio_path,
            fp16=False,
            language="en",
            temperature=0.0,
            condition_on_previous_text=False,
            beam_size=5,
            best_of=3,
            word_timestamps=False,
        )
        transcript = result.get("text", "").strip()
        # compute ASR confidence proxy
        asr_conf = compute_asr_confidence_from_whisper_result(result)
        # compute semantic similarity
        sim = compute_semantic_similarity(reference_answer, transcript)
        score = round(sim * SCALE_TO, 2)

        # save in session
        st.session_state.last_score = score
        st.session_state.last_sim = sim
        st.session_state.last_asr_conf = asr_conf
        st.session_state.last_transcript = transcript
        st.session_state.last_audio = audio_path

        # Display transcript and badges
        st.markdown("<div style='margin-top:10px'><strong>Transcript</strong></div>", unsafe_allow_html=True)
        st.text_area(" ", transcript, height=120)
        # badges
        badge_html = format_badge("Semantic", f"{sim:.3f}", strong=True)
        badge_html += format_badge("ASR confidence", f"{asr_conf if asr_conf is not None else 'N/A'}", strong=False)
        st.markdown(badge_html, unsafe_allow_html=True)

        # Best reference
        st.markdown("<div style='margin-top:14px'><strong>Best reference</strong></div>", unsafe_allow_html=True)
        st.markdown(f"<div style='padding:8px 12px;background:rgba(255,255,255,0.02);border-radius:10px'>{reference_answer}</div>", unsafe_allow_html=True)

        # Show metrics as Streamlit metrics for visibility
        st.metric("Semantic Similarity", f"{sim:.3f}")
        st.metric("Final Score (0-10)", score)

        # Log
        os.makedirs("outputs", exist_ok=True)
        log_path = "outputs/frontend_log.txt"
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(
                f"Timestamp: {datetime.datetime.now()}\n"
                f"Question: {st.session_state.current_question}\n"
                f"Audio File: {audio_path}\n"
                f"Transcript: {transcript}\n"
                f"ASR_conf: {asr_conf}\n"
                f"Semantic: {sim}\n"
                f"Score: {score}\n"
                f"{'-'*60}\n"
            )

        st.success("✅ Evaluation complete! Logged in outputs/frontend_log.txt.")

    else:
        st.write(f"▶ Press **Record ({RECORD_SECONDS}s)** to start. Speak clearly into your mic.")

    # show last recorded audio and transcript if exists
    if st.session_state.last_audio:
        st.markdown("<hr/>", unsafe_allow_html=True)
        st.markdown("<div class='muted-label'>Recorded Audio</div>", unsafe_allow_html=True)
        st.audio(st.session_state.last_audio, format="audio/wav")
        st.markdown("<div style='margin-top:8px'><strong>Transcript</strong></div>", unsafe_allow_html=True)
        st.text_area("last_transcript", st.session_state.last_transcript, height=120)

    # Retry and Next buttons
    r1, r2 = st.columns([1, 1])
    with r1:
        if st.button("Retry This Question"):
            st.session_state.last_score = None
            st.session_state.last_sim = None
            st.session_state.last_asr_conf = None
            st.session_state.last_transcript = ""
            st.session_state.last_audio = None
            st.rerun()
    with r2:
        if st.button("Next Question (manual)"):
            st.session_state.current_question = random.choice(questions)
            st.session_state.last_score = None
            st.session_state.last_sim = None
            st.session_state.last_asr_conf = None
            st.session_state.last_transcript = ""
            st.session_state.last_audio = None
            st.rerun()

# close main card div
st.markdown("</div>", unsafe_allow_html=True)
