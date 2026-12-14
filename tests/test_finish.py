from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audio_tools.cli import main
from conftest import FakeAudioBins, read_pcm16_wav, write_pcm16_wav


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


def test_finish_skips_afconvert_when_format_already_matches(
    tmp_path: Path,
    fake_audio_bins: FakeAudioBins,
) -> None:
    sr = 16000
    t = np.arange(int(0.050 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--rate", "16000", "--mono"])

    assert rc == 0
    assert out.exists()
    assert fake_audio_bins.afconvert_calls() == []
    assert fake_audio_bins.afplay_calls() == []


def test_finish_converts_rate_and_mono_via_afconvert(
    tmp_path: Path,
    fake_audio_bins: FakeAudioBins,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 44100
    t = np.arange(int(0.100 * sr)) / sr
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    stereo = np.column_stack([tone, tone])
    inp = write_pcm16_wav(tmp_path / "stereo_44k.wav", stereo, sr)
    out = tmp_path / "mono_16k.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--rate", "16000", "--mono"])

    assert rc == 0
    calls = fake_audio_bins.afconvert_calls()
    assert len(calls) == 1
    args = calls[0]
    assert args[:6] == ["-f", "WAVE", "-d", "LEI16@16000", "-c", "1"]
    assert args[6] == str(inp)
    assert args[7] != str(out)  # converted into a scratch directory

    samples, out_sr, out_ch = read_pcm16_wav(out)
    assert out_sr == 16000
    assert out_ch == 1
    assert len(samples) > 0
    stdout = capsys.readouterr().out
    assert "16000 Hz" in stdout
    assert "mono" in stdout


def test_finish_pitch_shifts_mono_and_stereo(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.200 * sr)) / sr
    tone = 0.5 * np.sin(2 * np.pi * 440.0 * t)
    mono_inp = write_pcm16_wav(tmp_path / "mono.wav", tone, sr)
    stereo_inp = write_pcm16_wav(tmp_path / "stereo.wav", np.column_stack([tone, -tone]), sr)

    out_base = tmp_path / "base.wav"
    out_up = tmp_path / "up.wav"
    out_down = tmp_path / "down.wav"
    out_stereo_up = tmp_path / "stereo_up.wav"

    assert main(["finish", str(mono_inp), "--out", str(out_base), "--pitch", "1.0"]) == 0
    assert main(["finish", str(mono_inp), "--out", str(out_up), "--pitch", "2.0"]) == 0
    assert main(["finish", str(mono_inp), "--out", str(out_down), "--pitch", "0.5"]) == 0
    assert main(["finish", str(stereo_inp), "--out", str(out_stereo_up), "--pitch", "1.5"]) == 0

    s_base, _, _ = read_pcm16_wav(out_base)
    s_up, _, ch_up = read_pcm16_wav(out_up)
    s_down, _, ch_down = read_pcm16_wav(out_down)
    s_stereo, _, ch_stereo = read_pcm16_wav(out_stereo_up)

    assert ch_up == 1
    assert ch_down == 1
    assert ch_stereo == 2
    assert abs(len(s_up) - len(s_base) / 2.0) <= 2
    assert abs(len(s_down) - len(s_base) * 2.0) <= 2
    assert abs(len(s_stereo) - len(s_base) / 1.5) <= 2
    # Fade-in/fade-out still applied after pitch shift
    assert abs(s_up[0, 0]) < 1e-4
    assert abs(s_up[-1, 0]) < 1e-4
    # Stereo channels remain opposite polarity
    assert np.allclose(s_stereo[:, 0], -s_stereo[:, 1], atol=2e-4)


def test_finish_play_invokes_afplay_after_write(
    tmp_path: Path,
    fake_audio_bins: FakeAudioBins,
) -> None:
    sr = 16000
    t = np.arange(int(0.050 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--play"])

    assert rc == 0
    assert out.exists()
    assert fake_audio_bins.afplay_calls() == [[str(out)]]


def test_finish_failing_afconvert_exits_1(
    tmp_path: Path,
    fake_audio_bins: FakeAudioBins,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_audio_bins.install_afconvert(exit_code=2)
    sr = 44100
    t = np.arange(int(0.050 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--rate", "16000"])

    assert rc == 1
    assert not out.exists()
    assert "afconvert" in capsys.readouterr().err


def test_finish_missing_afconvert_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))
    sr = 44100
    t = np.arange(int(0.050 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--rate", "16000"])

    assert rc == 1
    assert not out.exists()
    assert "afconvert" in capsys.readouterr().err


def test_finish_failing_afplay_exits_1(
    tmp_path: Path,
    fake_audio_bins: FakeAudioBins,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_audio_bins.install_afplay(exit_code=1)
    sr = 16000
    t = np.arange(int(0.050 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--play"])

    assert rc == 1
    assert "afplay" in capsys.readouterr().err


def test_finish_missing_afplay_exits_1(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))
    sr = 16000
    t = np.arange(int(0.050 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--play"])

    assert rc == 1
    assert "afplay" in capsys.readouterr().err


def test_finish_rejects_non_positive_rate_and_pitch(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 16000
    t = np.arange(int(0.050 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    assert main(["finish", str(inp), "--out", str(out), "--rate", "0"]) == 1
    assert "Sample rate" in capsys.readouterr().err
    assert main(["finish", str(inp), "--out", str(out), "--pitch", "-1.0"]) == 1
    assert "Pitch ratio" in capsys.readouterr().err

