"""Core `audio finish` DSP pipeline."""

from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from audio_tools import AudioToolsError
from audio_tools.files import (
    inspect_wav_header,
    read_pcm16_wav,
    validate_output_path,
    write_pcm16_wav_atomic,
)

TRIM_THRESHOLD_DB = -45.0
PRE_ROLL_SEC = 0.005
TAIL_SEC = 0.030
FADE_IN_SEC = 0.004
FADE_OUT_SEC = 0.020
ACTIVE_RMS_WINDOW_SEC = 0.020
ACTIVE_RMS_THRESHOLD_DB = -40.0
SOFT_CEILING = 0.9
MAX_DRIVE_MULT = 2.2
GAIN_SEARCH_ITERS = 24


@dataclass(frozen=True)
class FinishResult:
    """Summary metrics for a finished WAV clip."""

    out_path: Path
    duration_sec: float
    sample_rate: int
    nchannels: int
    peak: float
    active_rms: float
    reference_rms: float | None = None

    def format_summary(self) -> str:
        ch_label = "mono" if self.nchannels == 1 else "stereo"
        summary = (
            f"{self.out_path}: {self.duration_sec:.3f}s, {self.sample_rate} Hz, "
            f"{ch_label}, peak={self.peak:.3f}, active_rms={self.active_rms:.3f}"
        )
        if self.reference_rms is not None:
            summary += f", reference_rms={self.reference_rms:.3f}"
        return summary


def compute_active_rms(samples: np.ndarray, sample_rate: int) -> float:
    """Compute active RMS over 20 ms windows within -40 dB of the loudest window."""
    if len(samples) == 0:
        return 0.0
    win = max(1, int(round(ACTIVE_RMS_WINDOW_SEC * sample_rate)))
    n_full = len(samples) // win
    if n_full == 0:
        return float(np.sqrt(np.mean(samples**2)))

    trimmed = samples[: n_full * win]
    windows = trimmed.reshape(n_full, win, samples.shape[1])
    win_rms = np.sqrt(np.mean(windows**2, axis=(1, 2)))
    max_rms = float(np.max(win_rms))
    if max_rms == 0.0:
        return 0.0

    threshold = max_rms * (10.0 ** (ACTIVE_RMS_THRESHOLD_DB / 20.0))
    active = win_rms[win_rms >= threshold]
    return float(np.sqrt(np.mean(active**2)))


def trim_silence(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim leading/trailing silence below -45 dB of peak with 5 ms pre-roll and 30 ms tail."""
    peak = float(np.max(np.abs(samples)))
    if peak == 0.0:
        raise AudioToolsError("Input audio is silent")

    threshold = peak * (10.0 ** (TRIM_THRESHOLD_DB / 20.0))
    frame_max = np.max(np.abs(samples), axis=1)
    active = np.flatnonzero(frame_max > threshold)
    if len(active) == 0:
        raise AudioToolsError("Input audio is silent")

    pre_roll = int(round(PRE_ROLL_SEC * sample_rate))
    tail = int(round(TAIL_SEC * sample_rate))
    start = max(0, int(active[0]) - pre_roll)
    end = min(len(samples), int(active[-1]) + 1 + tail)
    return samples[start:end]


def remove_dc_offset(samples: np.ndarray) -> np.ndarray:
    """Subtract per-channel DC offset (mean)."""
    return samples - np.mean(samples, axis=0, keepdims=True)


def pitch_shift(samples: np.ndarray, pitch: float) -> np.ndarray:
    """Resample each channel via linear interpolation (>1 raises/shortens, <1 lowers/lengthens)."""
    if pitch == 1.0:
        return samples
    if pitch <= 0.0:
        raise AudioToolsError(f"Pitch ratio must be positive, got {pitch}")
    n_frames, n_channels = samples.shape
    new_len = max(1, int(round(n_frames / pitch)))
    x_old = np.arange(n_frames, dtype=np.float64)
    x_new = np.arange(new_len, dtype=np.float64) * pitch
    return np.column_stack([np.interp(x_new, x_old, samples[:, ch]) for ch in range(n_channels)])


def apply_fades(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply 4 ms linear fade-in and 20 ms cosine fade-out (each capped at len // 4)."""
    n_frames = len(samples)
    out = samples.copy()
    cap = n_frames // 4
    if cap == 0:
        return out

    fade_in = min(int(round(FADE_IN_SEC * sample_rate)), cap)
    if fade_in > 0:
        ramp_in = np.linspace(0.0, 1.0, fade_in, endpoint=False)[:, None]
        out[:fade_in] *= ramp_in

    fade_out = min(int(round(FADE_OUT_SEC * sample_rate)), cap)
    if fade_out > 0:
        ramp_out = (0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out))))[:, None]
        out[-fade_out:] *= ramp_out

    return out


def match_loudness(
    samples: np.ndarray,
    sample_rate: int,
    target_rms: float,
) -> np.ndarray:
    """Binary-search a shared gain under soft ceiling 0.9 * tanh(g * x / 0.9)."""
    if not math.isfinite(target_rms) or target_rms <= 0.0:
        raise AudioToolsError(f"Target RMS must be a positive finite number, got {target_rms}")
    peak = float(np.max(np.abs(samples)))
    if peak == 0.0:
        return samples.copy()

    lo = 0.0
    hi = MAX_DRIVE_MULT * (SOFT_CEILING / peak)
    for _ in range(GAIN_SEARCH_ITERS):
        mid = 0.5 * (lo + hi)
        candidate = SOFT_CEILING * np.tanh(mid * samples / SOFT_CEILING)
        if compute_active_rms(candidate, sample_rate) < target_rms:
            lo = mid
        else:
            hi = mid

    gain = 0.5 * (lo + hi)
    return SOFT_CEILING * np.tanh(gain * samples / SOFT_CEILING)


def _run_subprocess(cmd: list[str], binary_name: str) -> None:
    """Run an external binary and translate missing/failing invocations to AudioToolsError."""
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except FileNotFoundError as exc:
        raise AudioToolsError(f"Required binary '{binary_name}' not found on PATH") from exc
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip()
        suffix = f": {detail}" if detail else ""
        raise AudioToolsError(
            f"'{binary_name}' failed with exit code {exc.returncode}{suffix}"
        ) from exc


def _load_for_finish(
    input_path: Path,
    *,
    rate: int | None,
    mono: bool,
) -> tuple[np.ndarray, int, int]:
    """Load input WAV as 16-bit PCM, converting via afconvert only if rate/channels differ."""
    in_rate, in_channels = inspect_wav_header(input_path)
    target_rate = rate if rate is not None else in_rate
    target_channels = 1 if mono else in_channels

    if target_rate == in_rate and target_channels == in_channels:
        return read_pcm16_wav(input_path)

    with tempfile.TemporaryDirectory(prefix="audio_tools_") as tmp_dir:
        converted_path = Path(tmp_dir) / "converted.wav"
        _run_subprocess(
            [
                "afconvert",
                "-f",
                "WAVE",
                "-d",
                f"LEI16@{target_rate}",
                "-c",
                str(target_channels),
                str(input_path),
                str(converted_path),
            ],
            "afconvert",
        )
        return read_pcm16_wav(converted_path)


def finish_clip(
    input_path: Path,
    out_path: Path,
    *,
    rate: int | None = None,
    mono: bool = False,
    pitch: float = 1.0,
    play: bool = False,
    force: bool = False,
    reference_path: Path | None = None,
    target_rms: float | None = None,
) -> FinishResult:
    """Run the core `audio finish` pipeline and write output atomically."""
    if reference_path is not None and target_rms is not None:
        raise AudioToolsError("Cannot specify both reference_path and target_rms")
    if rate is not None and rate <= 0:
        raise AudioToolsError(f"Sample rate must be positive, got {rate}")
    if pitch <= 0.0:
        raise AudioToolsError(f"Pitch ratio must be positive, got {pitch}")

    protected_inputs = [input_path]
    if reference_path is not None:
        protected_inputs.append(reference_path)
    validate_output_path(out_path, protected_inputs, force=force)

    samples, sample_rate, nchannels = _load_for_finish(
        input_path,
        rate=rate,
        mono=mono,
    )

    resolved_target_rms = target_rms
    if reference_path is not None:
        ref_samples, ref_sr, _ = read_pcm16_wav(reference_path)
        resolved_target_rms = compute_active_rms(ref_samples, ref_sr)
        if resolved_target_rms == 0.0:
            raise AudioToolsError(f"Reference cue is silent: {reference_path}")

    processed = trim_silence(samples, sample_rate)
    processed = remove_dc_offset(processed)
    processed = pitch_shift(processed, pitch)
    processed = apply_fades(processed, sample_rate)
    if resolved_target_rms is not None:
        processed = match_loudness(processed, sample_rate, resolved_target_rms)

    write_pcm16_wav_atomic(out_path, processed, sample_rate)
    if play:
        _run_subprocess(["afplay", str(out_path)], "afplay")

    peak = float(np.max(np.abs(processed)))
    rms = compute_active_rms(processed, sample_rate)
    return FinishResult(
        out_path=out_path,
        duration_sec=len(processed) / sample_rate,
        sample_rate=sample_rate,
        nchannels=nchannels,
        peak=peak,
        active_rms=rms,
        reference_rms=resolved_target_rms,
    )
