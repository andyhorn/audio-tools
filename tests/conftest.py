from __future__ import annotations

import json
import os
import stat
import sys
import wave
from pathlib import Path

import numpy as np
import pytest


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


_FAKE_AFCONVERT_SCRIPT = """#!{python}
import json
import sys
import wave
from pathlib import Path
import numpy as np

log_path = Path({log_path!r})
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as f:
    f.write(json.dumps(args) + "\\n")

if {exit_code} != 0:
    sys.stderr.write("fake afconvert error\\n")
    sys.exit({exit_code})

# Parse: -f WAVE -d LEI16@<rate> -c <channels> <src> <dst>
rate = None
channels = None
positional = []
i = 0
while i < len(args):
    if args[i] == "-f":
        i += 2
    elif args[i] == "-d":
        fmt = args[i + 1]
        if "@" in fmt:
            rate = int(fmt.split("@", 1)[1])
        i += 2
    elif args[i] == "-c":
        channels = int(args[i + 1])
        i += 2
    else:
        positional.append(args[i])
        i += 1

src, dst = Path(positional[0]), Path(positional[1])
with wave.open(str(src), "rb") as wf:
    in_ch = wf.getnchannels()
    in_sw = wf.getsampwidth()
    in_sr = wf.getframerate()
    raw = wf.readframes(wf.getnframes())

if in_sw == 2:
    data = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    data = data.reshape(-1, in_ch)
else:
    # Fallback synthetic tone if input was non-16-bit
    t = np.arange(int(0.1 * (rate or in_sr))) / (rate or in_sr)
    data = (0.5 * np.sin(2 * np.pi * 440.0 * t))[:, None]
    in_ch = 1
    in_sr = rate or in_sr

out_sr = rate or in_sr
out_ch = channels or in_ch

if out_ch == 1 and in_ch > 1:
    data = np.mean(data, axis=1, keepdims=True)
elif out_ch == 2 and in_ch == 1:
    data = np.repeat(data, 2, axis=1)

if out_sr != in_sr:
    new_len = max(1, int(round(len(data) * out_sr / in_sr)))
    x_old = np.arange(len(data), dtype=np.float64)
    x_new = np.linspace(0.0, len(data) - 1, new_len)
    data = np.column_stack([np.interp(x_new, x_old, data[:, c]) for c in range(out_ch)])

pcm = np.clip(np.round(data * 32767.0), -32768, 32767).astype("<i2")
with wave.open(str(dst), "wb") as wf:
    wf.setnchannels(out_ch)
    wf.setsampwidth(2)
    wf.setframerate(out_sr)
    wf.writeframes(pcm.tobytes())
"""

_FAKE_AFPLAY_SCRIPT = """#!{python}
import json
import sys
from pathlib import Path

log_path = Path({log_path!r})
with log_path.open("a", encoding="utf-8") as f:
    f.write(json.dumps(sys.argv[1:]) + "\\n")

if {exit_code} != 0:
    sys.stderr.write("fake afplay error\\n")
    sys.exit({exit_code})
"""


class FakeAudioBins:
    """Helper to inspect fake afconvert/afplay invocations on PATH."""

    def __init__(self, bin_dir: Path, afconvert_log: Path, afplay_log: Path) -> None:
        self.bin_dir = bin_dir
        self.afconvert_log = afconvert_log
        self.afplay_log = afplay_log

    def afconvert_calls(self) -> list[list[str]]:
        if not self.afconvert_log.exists():
            return []
        return [json.loads(line) for line in self.afconvert_log.read_text().splitlines() if line]

    def afplay_calls(self) -> list[list[str]]:
        if not self.afplay_log.exists():
            return []
        return [json.loads(line) for line in self.afplay_log.read_text().splitlines() if line]

    def install_afconvert(self, exit_code: int = 0) -> None:
        script = _FAKE_AFCONVERT_SCRIPT.format(
            python=sys.executable,
            log_path=str(self.afconvert_log),
            exit_code=exit_code,
        )
        path = self.bin_dir / "afconvert"
        path.write_text(script, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)

    def install_afplay(self, exit_code: int = 0) -> None:
        script = _FAKE_AFPLAY_SCRIPT.format(
            python=sys.executable,
            log_path=str(self.afplay_log),
            exit_code=exit_code,
        )
        path = self.bin_dir / "afplay"
        path.write_text(script, encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IEXEC)


@pytest.fixture
def fake_audio_bins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeAudioBins:
    """Install fake afconvert and afplay executables onto PATH."""
    bin_dir = tmp_path / "fake_bin"
    bin_dir.mkdir()
    bins = FakeAudioBins(
        bin_dir=bin_dir,
        afconvert_log=tmp_path / "afconvert.jsonl",
        afplay_log=tmp_path / "afplay.jsonl",
    )
    bins.install_afconvert(exit_code=0)
    bins.install_afplay(exit_code=0)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    return bins
