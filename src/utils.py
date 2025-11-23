import os
import soundfile as sf
import numpy as np
import librosa

def ensure_dir(path):
    d = os.path.dirname(path)
    if d and not os.path.exists(d):
        os.makedirs(d, exist_ok=True)

def load_audio_resample(path, sr=16000):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Audio file not found: {path}")
    y, orig_sr = librosa.load(path, sr=None, mono=True)
    if orig_sr != sr:
        y = librosa.resample(y, orig_sr, sr)
    return y, sr

def save_audio(path, audio, sr=16000):
    ensure_dir(path)
    sf.write(path, audio, sr)
