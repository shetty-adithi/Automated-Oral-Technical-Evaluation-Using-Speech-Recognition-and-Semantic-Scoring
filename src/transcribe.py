import os
import whisper
import pandas as pd
import numpy as np
from tqdm import tqdm
from src import config

def load_asr_model(model_name):
    print(f"[ASR] Loading Whisper model: {model_name}")
    return whisper.load_model(model_name)

def transcribe_file(model, file_path):
    if not os.path.exists(file_path):
        return "", None
    r = model.transcribe(file_path, fp16=False)
    text = r.get("text", "").strip()
    if "segments" in r and len(r["segments"]) > 0:
        avg_logprob = np.mean([seg.get("avg_logprob", np.nan) for seg in r["segments"]])
        conf = float(np.exp(avg_logprob)) if not np.isnan(avg_logprob) else None
    else:
        conf = None
    return text, conf

def transcribe_from_df(df, audio_col=config.COLUMN_AUDIO):
    model = load_asr_model(config.WHISPER_MODEL)
    transcripts, confs = [], []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Transcribing"):
        text, conf = transcribe_file(model, row[audio_col])
        transcripts.append(text)
        confs.append(conf)
    df["transcribed_text"] = transcripts
    df["asr_confidence"] = confs
    return df
