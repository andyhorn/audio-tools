"""Word segmentation and clip writing for `audio split`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from audio_tools import AudioToolsError, AudioToolsUsageError
from audio_tools.files import (
    read_pcm16_wav,
    validate_output_path,
    write_pcm16_wav_atomic,
)
from audio_tools.tokens import tokenize_line

FRAME_SEC = 0.010
PAD_SEC = 0.050
FADE_SEC = 0.010
THRESHOLD_DB = -40.0
MIN_ABS_THRESHOLD = 1e-4


@dataclass(frozen=True)
class SplitResult:
    """Summary of an `audio split` run."""

    out_dir: Path
    clip_paths: list[Path]
    warnings: list[str]

    def format_summary(self) -> str:
        return f"Wrote {len(self.clip_paths)} clips to {self.out_dir}"


def _detect_segments(
    mono: np.ndarray,
    sample_rate: int,
    *,
    min_gap: float,
) -> list[tuple[int, int]]:
    """Detect active word segments via 10 ms frame RMS, merging gaps < min_gap."""
    frame_len = max(1, int(round(FRAME_SEC * sample_rate)))
    n_frames = len(mono) // frame_len
    if n_frames == 0:
        raise AudioToolsError("Recording is too short for 10 ms frame analysis")

    frames = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames**2, axis=1))
    max_rms = float(np.max(frame_rms))
    if max_rms == 0.0:
        raise AudioToolsError("Recording is silent")

    threshold = max(max_rms * (10.0 ** (THRESHOLD_DB / 20.0)), MIN_ABS_THRESHOLD)
    active = frame_rms >= threshold

    raw_segments: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0
    for idx, is_active in enumerate(active):
        if is_active and not in_seg:
            seg_start = idx * frame_len
            in_seg = True
        elif not is_active and in_seg:
            raw_segments.append((seg_start, idx * frame_len))
            in_seg = False
    if in_seg:
        raw_segments.append((seg_start, n_frames * frame_len))

    if not raw_segments:
        raise AudioToolsError("No active speech segments detected")

    min_gap_samples = int(round(min_gap * sample_rate))
    merged: list[tuple[int, int]] = [raw_segments[0]]
    for start, end in raw_segments[1:]:
        prev_start, prev_end = merged[-1]
        if start - prev_end < min_gap_samples:
            merged[-1] = (prev_start, end)
        else:
            merged.append((start, end))
    return merged


def _apply_clip_fades(clip: np.ndarray, sample_rate: int) -> np.ndarray:
    """Apply 10 ms linear fade-in and fade-out (each capped at len // 4)."""
    out = clip.copy()
    cap = len(out) // 4
    if cap == 0:
        return out

    fade = min(int(round(FADE_SEC * sample_rate)), cap)
    if fade > 0:
        ramp_in = np.linspace(0.0, 1.0, fade, endpoint=False)
        ramp_out = np.linspace(1.0, 0.0, fade)
        out[:fade] *= ramp_in
        out[-fade:] *= ramp_out
    return out


def _normalize_mean_rms(clips: list[np.ndarray]) -> list[np.ndarray]:
    """Normalize all clips to the mean RMS across clips."""
    rms_values = [float(np.sqrt(np.mean(c**2))) for c in clips]
    nonzero = [r for r in rms_values if r > 0.0]
    if not nonzero:
        return clips
    target_rms = float(np.mean(nonzero))
    normalized: list[np.ndarray] = []
    for clip, rms in zip(clips, rms_values):
        if rms > 0.0:
            normalized.append(clip * (target_rms / rms))
        else:
            normalized.append(clip)
    return normalized


def split_recording(
    recording_path: Path,
    out_dir: Path,
    *,
    text: str,
    min_gap: float = 0.12,
    force: bool = False,
) -> SplitResult:
    """Split a mono 16-bit WAV recording into one normalized clip per word."""
    if min_gap <= 0:
        raise AudioToolsUsageError("--min-gap must be greater than 0")

    tokenized = tokenize_line(text)
    samples, sample_rate, nchannels = read_pcm16_wav(recording_path)
    if nchannels != 1:
        raise AudioToolsError(
            f"Expected mono 16-bit WAV for split, got {nchannels} channels: {recording_path}"
        )

    mono = samples[:, 0]
    segments = _detect_segments(mono, sample_rate, min_gap=min_gap)
    if len(segments) != tokenized.total_tokens:
        raise AudioToolsError(
            f"Segment count mismatch: detected {len(segments)} segments, "
            f"expected {tokenized.total_tokens} tokens (including 2 markers)"
        )

    pad_samples = int(round(PAD_SEC * sample_rate))
    kept_segments = segments[1:-1]
    clips: list[np.ndarray] = []
    for seg_start, seg_end in kept_segments:
        start = max(0, seg_start - pad_samples)
        end = min(len(mono), seg_end + pad_samples)
        clips.append(_apply_clip_fades(mono[start:end], sample_rate))

    clips = _normalize_mean_rms(clips)

    clip_paths = [out_dir / name for name in tokenized.filenames]
    for clip_path in clip_paths:
        validate_output_path(clip_path, [recording_path], force=force)

    for clip_path, clip in zip(clip_paths, clips):
        write_pcm16_wav_atomic(clip_path, clip.reshape(-1, 1), sample_rate)

    return SplitResult(out_dir=out_dir, clip_paths=clip_paths, warnings=tokenized.warnings)
