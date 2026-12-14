import subprocess
import sys
from pathlib import Path

import numpy as np

from conftest import write_pcm16_wav


def _audio_bin() -> str:
    return str(Path(sys.executable).parent / "audio")


def test_python_m_audio_tools_invalid_args_exits_2() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "audio_tools", "--unknown-flag"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2


def test_audio_script_invalid_args_exits_2() -> None:
    result = subprocess.run(
        [_audio_bin(), "--unknown-flag"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2


def test_entry_points_help_exits_0() -> None:
    for cmd in ([_audio_bin(), "--help"], [sys.executable, "-m", "audio_tools", "--help"]):
        result = subprocess.run(cmd, capture_output=True, text=True)
        assert result.returncode == 0
        assert "finish" in result.stdout


def test_audio_script_finish_smoke(tmp_path: Path) -> None:
    sr = 16000
    t = np.arange(int(0.05 * sr)) / sr
    inp = write_pcm16_wav(tmp_path / "in.wav", 0.4 * np.sin(2 * np.pi * 440.0 * t), sr)
    out = tmp_path / "out.wav"

    result = subprocess.run(
        [_audio_bin(), "finish", str(inp), "--out", str(out)],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert out.exists()
    assert "16000 Hz" in result.stdout

