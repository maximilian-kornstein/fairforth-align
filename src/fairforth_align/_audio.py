"""Read any audio file as 16 kHz mono float32."""
from __future__ import annotations

import shutil
import subprocess

import numpy as np

RATE = 16000


def resample(samples: np.ndarray, rate: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim == 2:  # (frames, channels)
        samples = samples.mean(axis=1)
    if rate != RATE:
        import soxr

        samples = soxr.resample(samples, rate, RATE)
    return np.ascontiguousarray(samples, dtype=np.float32)


def load(path: str) -> np.ndarray:
    """WAV, FLAC, OGG and MP3 are read directly; anything else needs ffmpeg on the PATH."""
    import soundfile

    try:
        samples, rate = soundfile.read(path, dtype="float32", always_2d=True)
    except Exception as error:
        if not shutil.which("ffmpeg"):
            raise ValueError(f"cannot read {path}: {error}. Install ffmpeg to read this format, "
                             "or convert the file to WAV, FLAC or MP3.") from None
        command = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(RATE), "-"]
        raw = subprocess.run(command, capture_output=True, check=True).stdout
        return np.frombuffer(raw, dtype=np.float32).copy()
    return resample(samples, rate)
