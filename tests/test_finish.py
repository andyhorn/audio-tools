from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audio_tools.cli import main
from conftest import read_pcm16_wav, write_pcm16_wav


def test_finish_mono_trims_fades_and_prints_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 16000
    lead_silence = np.zeros(int(0.200 * sr))
    t = np.arange(int(0.100 * sr)) / sr
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    trail_silence = np.zeros(int(0.200 * sr))
    inp = write_pcm16_wav(tmp_path / "in.wav", np.concatenate([lead_silence, tone, trail_silence]), sr)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out)])

    assert rc == 0
    assert out.exists()
    samples, out_sr, out_ch = read_pcm16_wav(out)
    assert out_sr == sr
    assert out_ch == 1
    # 5 ms pre-roll + 100 ms tone + 30 ms tail = ~135 ms (2160 frames)
    assert 0.130 <= len(samples) / out_sr <= 0.140
    # Fade-in starts at 0, fade-out ends at 0
    assert abs(samples[0, 0]) < 1e-4
    assert abs(samples[-1, 0]) < 1e-4

    stdout = capsys.readouterr().out
    assert "16000 Hz" in stdout
    assert "mono" in stdout
    assert "peak=" in stdout
    assert "active_rms=" in stdout


def test_finish_stereo_preserves_rate_channels_alignment_and_removes_dc(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 44100
    n_total = int(0.400 * sr)
    stereo = np.zeros((n_total, 2), dtype=np.float64)

    # Left channel active at 100..150 ms with positive DC bias
    t = np.arange(int(0.050 * sr)) / sr
    l_start = int(0.100 * sr)
    stereo[l_start : l_start + len(t), 0] = 0.25 + 0.25 * np.sin(2 * np.pi * 440.0 * t)

    # Right channel active at 200..250 ms with negative DC bias
    r_start = int(0.200 * sr)
    stereo[r_start : r_start + len(t), 1] = -0.20 + 0.20 * np.sin(2 * np.pi * 440.0 * t)

    inp = write_pcm16_wav(tmp_path / "stereo.wav", stereo, sr)
    out = tmp_path / "stereo_out.wav"

    rc = main(["finish", str(inp), "--out", str(out)])

    assert rc == 0
    samples, out_sr, out_ch = read_pcm16_wav(out)
    assert out_sr == sr
    assert out_ch == 2
    # Union of [100ms..150ms] and [200ms..250ms] + 5ms pre-roll + 30ms tail = ~185 ms
    assert 0.180 <= len(samples) / out_sr <= 0.190
    # Per-channel DC offset removed (mean reduced from ~0.068 / ~-0.054 to near 0)
    assert abs(float(np.mean(samples[:, 0]))) < 0.01
    assert abs(float(np.mean(samples[:, 1]))) < 0.01

    stdout = capsys.readouterr().out
    assert "44100 Hz" in stdout
    assert "stereo" in stdout
    assert "reference_rms=" not in stdout


def test_finish_rms_matches_target_loudness_and_reports_reference_rms(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 16000
    t = np.arange(int(0.200 * sr)) / sr
    # Quiet sine wave: amplitude 0.05 -> active RMS ~ 0.0354
    tone = 0.05 * np.sin(2 * np.pi * 440.0 * t)
    inp = write_pcm16_wav(tmp_path / "quiet.wav", tone, sr)
    out = tmp_path / "matched.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--rms", "0.25"])

    assert rc == 0
    samples, out_sr, out_ch = read_pcm16_wav(out)
    assert out_sr == sr
    assert out_ch == 1
    out_rms = float(np.sqrt(np.mean(samples**2)))
    assert abs(out_rms - 0.25) < 0.02

    stdout = capsys.readouterr().out
    assert "reference_rms=0.250" in stdout


def test_finish_reference_cue_matches_active_rms_using_reference_rate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Input: 16000 Hz quiet sine
    in_sr = 16000
    t_in = np.arange(int(0.200 * in_sr)) / in_sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.05 * np.sin(2 * np.pi * 440.0 * t_in), in_sr)

    # Reference cue: 44100 Hz with 500 ms silence + 200 ms tone at 0.40 amplitude (active RMS ~ 0.283)
    ref_sr = 44100
    ref_silence = np.zeros(int(0.500 * ref_sr))
    t_ref = np.arange(int(0.200 * ref_sr)) / ref_sr
    ref_tone = 0.40 * np.sin(2 * np.pi * 440.0 * t_ref)
    ref = write_pcm16_wav(tmp_path / "ref.wav", np.concatenate([ref_silence, ref_tone]), ref_sr)

    out = tmp_path / "matched.wav"
    rc = main(["finish", str(inp), "--out", str(out), "--reference", str(ref)])

    assert rc == 0
    samples, out_sr, _ = read_pcm16_wav(out)
    assert out_sr == in_sr
    expected_rms = 0.40 / np.sqrt(2.0)  # ~0.2828
    out_rms = float(np.sqrt(np.mean(samples**2)))
    assert abs(out_rms - expected_rms) < 0.02

    stdout = capsys.readouterr().out
    assert f"reference_rms={expected_rms:.3f}" in stdout


def test_finish_loudness_soft_ceiling_and_stereo_balance(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.200 * sr)) / sr
    # Stereo clip with 2:1 L/R ratio and a sharp transient peak, asked for high target RMS (0.80)
    left = 0.20 * np.sin(2 * np.pi * 440.0 * t)
    right = 0.10 * np.sin(2 * np.pi * 440.0 * t)
    stereo = np.column_stack([left, right])
    inp = write_pcm16_wav(tmp_path / "stereo.wav", stereo, sr)
    out = tmp_path / "loud.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--rms", "0.80"])

    assert rc == 0
    samples, _, out_ch = read_pcm16_wav(out)
    assert out_ch == 2
    peak = float(np.max(np.abs(samples)))
    # Soft ceiling 0.9 * tanh(...) keeps peak <= 0.9 (never clips to 1.0)
    # At max drive 2.2x * (0.9 / peak_in), peak_out = 0.9 * tanh(2.2) ~ 0.878
    assert 0.85 <= peak <= 0.905

    # Left remains louder than right (single shared gain)
    l_rms = float(np.sqrt(np.mean(samples[:, 0] ** 2)))
    r_rms = float(np.sqrt(np.mean(samples[:, 1] ** 2)))
    assert l_rms > r_rms


def test_finish_stereo_loudness_match_preserves_balance(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.200 * sr)) / sr
    left = 0.10 * np.sin(2 * np.pi * 440.0 * t)
    right = 0.05 * np.sin(2 * np.pi * 440.0 * t)
    inp = write_pcm16_wav(tmp_path / "stereo.wav", np.column_stack([left, right]), sr)
    out = tmp_path / "matched.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--rms", "0.10"])

    assert rc == 0
    samples, _, out_ch = read_pcm16_wav(out)
    assert out_ch == 2
    l_rms = float(np.sqrt(np.mean(samples[:, 0] ** 2)))
    r_rms = float(np.sqrt(np.mean(samples[:, 1] ** 2)))
    assert abs((l_rms / r_rms) - 2.0) < 0.05

