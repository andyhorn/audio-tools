"""Shared WAV I/O, path-safety, overwrite guard, and atomic write helpers."""

from __future__ import annotations

import os
import tempfile
import wave
from pathlib import Path

import numpy as np

from audio_tools import AudioToolsError


def _paths_collide(path_a: Path, path_b: Path) -> bool:
    """Return True if two paths refer to the same file."""
    if path_a.exists() and path_b.exists():
        return os.path.samefile(path_a, path_b)
    return path_a.resolve() == path_b.resolve()


def validate_output_path(
    out_path: Path,
    input_paths: list[Path],
    *,
    force: bool,
) -> None:
    """Enforce path safety (never collide with inputs) and overwrite guard."""
    for inp in input_paths:
        if _paths_collide(out_path, inp):
            raise AudioToolsError(
                f"Refusing to write output to input path: {out_path}"
            )
    if out_path.exists() and not force:
        raise AudioToolsError(
            f"Output file already exists (pass -f/--force to overwrite): {out_path}"
        )


def inspect_wav_header(path: Path) -> tuple[int, int]:
    """Return (sample_rate, nchannels) from a WAV header."""
    if not path.exists():
        raise AudioToolsError(f"Input file not found: {path}")
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getframerate(), wf.getnchannels()
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioToolsError(f"Failed to read WAV file '{path}': {exc}") from exc


def read_pcm16_wav(path: Path) -> tuple[np.ndarray, int, int]:
    """Read a 16-bit mono or stereo PCM WAV file.

    Returns (samples_float64_NxC, sample_rate, nchannels).
    """
    if not path.exists():
        raise AudioToolsError(f"Input file not found: {path}")
    try:
        with wave.open(str(path), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            sample_rate = wf.getframerate()
            comptype = wf.getcomptype()
            nframes = wf.getnframes()
            raw = wf.readframes(nframes)
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioToolsError(f"Failed to read WAV file '{path}': {exc}") from exc

    if comptype != "NONE":
        raise AudioToolsError(f"Unsupported compressed WAV format '{comptype}': {path}")
    if sampwidth != 2:
        raise AudioToolsError(
            f"Unsupported WAV sample width {sampwidth * 8}-bit (expected 16-bit PCM): {path}"
        )
    if nchannels not in (1, 2):
        raise AudioToolsError(
            f"Unsupported channel count {nchannels} (expected mono or stereo): {path}"
        )
    if nframes == 0:
        raise AudioToolsError(f"Input WAV has no audio frames: {path}")

    samples = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    return samples.reshape(-1, nchannels), sample_rate, nchannels


def write_pcm16_wav_atomic(
    out_path: Path,
    samples: np.ndarray,
    sample_rate: int,
) -> None:
    """Write float64 samples shaped (N, C) as 16-bit PCM WAV atomically."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(samples * 32767.0), -32768, 32767).astype("<i2")
    nchannels = samples.shape[1]

    fd, tmp_name = tempfile.mkstemp(
        dir=out_path.parent,
        prefix=f".{out_path.stem}_",
        suffix=".tmp.wav",
    )
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        with wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(nchannels)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())
        os.replace(tmp_path, out_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
