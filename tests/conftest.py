from __future__ import annotations

import wave
from pathlib import Path

import numpy as np


def write_pcm16_wav(
    path: Path,
    samples: np.ndarray,
    sample_rate: int = 16000,
) -> Path:
    """Write float samples in [-1, 1] (shape (N,) or (N, C)) as 16-bit PCM WAV."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 1:
        nchannels = 1
    elif arr.ndim == 2:
        nchannels = arr.shape[1]
    else:
        raise ValueError(f"Expected 1D or 2D array, got {arr.ndim}D")

    pcm = np.clip(np.round(arr * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def read_pcm16_wav(path: Path) -> tuple[np.ndarray, int, int]:
    """Read a 16-bit PCM WAV as (float64 array of shape (N, C), sample_rate, nchannels)."""
    with wave.open(str(path), "rb") as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    assert sampwidth == 2
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return data.reshape(-1, nchannels), sample_rate, nchannels
