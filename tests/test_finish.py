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

