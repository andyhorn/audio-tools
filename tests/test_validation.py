from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from audio_tools.cli import main
from conftest import read_pcm16_wav, write_pcm16_wav


def _write_raw_wav(path: Path, nchannels: int, sampwidth: int, sample_rate: int, nframes: int) -> Path:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(nchannels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x01" * (nframes * nchannels * sampwidth))
    return path


def test_silent_clip_exits_1_without_writing_output(tmp_path: Path) -> None:
    inp = write_pcm16_wav(tmp_path / "silent.wav", np.zeros(1600), 16000)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out)])

    assert rc == 1
    assert not out.exists()


def test_non_16bit_wav_exits_1_without_writing_output(tmp_path: Path) -> None:
    inp = _write_raw_wav(tmp_path / "8bit.wav", nchannels=1, sampwidth=1, sample_rate=16000, nframes=1600)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out)])

    assert rc == 1
    assert not out.exists()


def test_more_than_2_channels_exits_1_without_writing_output(tmp_path: Path) -> None:
    inp = _write_raw_wav(tmp_path / "3ch.wav", nchannels=3, sampwidth=2, sample_rate=16000, nframes=1600)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out)])

    assert rc == 1
    assert not out.exists()


def test_corrupt_wav_exits_1_without_writing_output(tmp_path: Path) -> None:
    inp = tmp_path / "not_a_wav.wav"
    inp.write_bytes(b"not a valid wav file")
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out)])

    assert rc == 1
    assert not out.exists()


def test_overwrite_guard_requires_force(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.05 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "existing.wav"
    sentinel = b"keep-me"
    out.write_bytes(sentinel)

    rc_no_force = main(["finish", str(inp), "--out", str(out)])
    assert rc_no_force == 1
    assert out.read_bytes() == sentinel

    rc_force = main(["finish", str(inp), "--out", str(out), "--force"])
    assert rc_force == 0
    samples, out_sr, out_ch = read_pcm16_wav(out)
    assert out_sr == sr
    assert out_ch == 1
    assert len(samples) > 0


def test_output_resolving_to_input_refused_even_with_force(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.05 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    original_bytes = inp.read_bytes()

    # Same path
    assert main(["finish", str(inp), "--out", str(inp), "-f"]) == 1
    assert inp.read_bytes() == original_bytes

    # Symlink to input
    link = tmp_path / "link.wav"
    link.symlink_to(inp)
    assert main(["finish", str(inp), "--out", str(link), "-f"]) == 1
    assert inp.read_bytes() == original_bytes

    # Relative traversal resolving to input
    subdir = tmp_path / "sub"
    subdir.mkdir()
    rel = subdir / ".." / "in.wav"
    assert main(["finish", str(inp), "--out", str(rel), "-f"]) == 1
    assert inp.read_bytes() == original_bytes


def test_reference_and_rms_mutually_exclusive_exit_2(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.05 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    ref = write_pcm16_wav(tmp_path / "ref.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    with pytest.raises(SystemExit) as exc_info:
        main(["finish", str(inp), "--out", str(out), "--reference", str(ref), "--rms", "0.2"])

    assert exc_info.value.code == 2
    assert not out.exists()


def test_output_resolving_to_reference_refused_even_with_force(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.05 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    ref = write_pcm16_wav(tmp_path / "ref.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    original_ref_bytes = ref.read_bytes()

    assert main(["finish", str(inp), "--out", str(ref), "--reference", str(ref), "-f"]) == 1
    assert ref.read_bytes() == original_ref_bytes

    link = tmp_path / "ref_link.wav"
    link.symlink_to(ref)
    assert main(["finish", str(inp), "--out", str(link), "--reference", str(ref), "-f"]) == 1
    assert ref.read_bytes() == original_ref_bytes


def test_silent_reference_cue_exits_1_without_writing_output(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.05 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.5 * np.sin(2 * np.pi * 440.0 * t), sr)
    ref = write_pcm16_wav(tmp_path / "silent_ref.wav", np.zeros(1600), sr)
    out = tmp_path / "out.wav"

    rc = main(["finish", str(inp), "--out", str(out), "--reference", str(ref)])

    assert rc == 1
    assert not out.exists()
