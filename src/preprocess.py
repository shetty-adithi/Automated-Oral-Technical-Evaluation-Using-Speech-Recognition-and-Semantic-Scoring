from src.utils import load_audio_resample, save_audio
import numpy as np

def normalize_rms(y, target_rms=0.1):
    rms = np.sqrt(np.mean(y**2))
    if rms == 0:
        return y
    return y * (target_rms / rms)

def process_and_save(input_path, output_path, sr=16000, target_rms=0.08):
    y, _ = load_audio_resample(input_path, sr=sr)
    y = normalize_rms(y, target_rms=target_rms)
    save_audio(output_path, y, sr)
