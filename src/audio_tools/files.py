"""Shared WAV I/O, path-safety, overwrite guard, and atomic write helpers."""

from __future__ import annotations

import os
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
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


@contextmanager
def _open_wav_read(path: Path) -> Iterator[wave.Wave_read]:
    """Open a WAV file for reading with consistent missing/corrupt error handling."""
    if not path.exists():
        raise AudioToolsError(f"Input file not found: {path}")
    try:
        with wave.open(str(path), "rb") as wf:
            yield wf
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioToolsError(f"Failed to read WAV file '{path}': {exc}") from exc


def inspect_wav_header(path: Path) -> tuple[int, int]:
    """Return (sample_rate, nchannels) from a WAV header."""
    with _open_wav_read(path) as wf:
        return wf.getframerate(), wf.getnchannels()


def read_pcm16_wav(path: Path) -> tuple[np.ndarray, int, int]:
    """Read a 16-bit mono or stereo PCM WAV file.

    Returns (samples_float64_NxC, sample_rate, nchannels).
    """
    with _open_wav_read(path) as wf:
        nchannels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        comptype = wf.getcomptype()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)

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


def apply_edge_fades(
    samples: np.ndarray,
    sample_rate: int,
    *,
    fade_in_sec: float,
    fade_out_sec: float,
    cosine_out: bool = False,
) -> np.ndarray:
    """Apply fade-in and fade-out ramps (each capped at len // 4) to 1D or 2D samples."""
    out = samples.copy()
    cap = len(out) // 4
    if cap == 0:
        return out

    def _shape(ramp: np.ndarray) -> np.ndarray:
        return ramp[:, None] if out.ndim == 2 else ramp

    fade_in = min(int(round(fade_in_sec * sample_rate)), cap)
    if fade_in > 0:
        ramp_in = np.linspace(0.0, 1.0, fade_in, endpoint=False)
        out[:fade_in] *= _shape(ramp_in)

    fade_out = min(int(round(fade_out_sec * sample_rate)), cap)
    if fade_out > 0:
        if cosine_out:
            ramp_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out)))
        else:
            ramp_out = np.linspace(1.0, 0.0, fade_out)
        out[-fade_out:] *= _shape(ramp_out)

    return out
