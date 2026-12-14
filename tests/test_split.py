from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from audio_tools.cli import main
from conftest import read_pcm16_wav, write_pcm16_wav


def _make_spoken_recording(
    path: Path,
    amplitudes: list[float],
    *,
    sr: int = 16000,
    word_sec: float = 0.100,
    gap_sec: float = 0.200,
    edge_sec: float = 0.100,
) -> Path:
    parts: list[np.ndarray] = [np.zeros(int(edge_sec * sr))]
    t = np.arange(int(word_sec * sr)) / sr
    for idx, amp in enumerate(amplitudes):
        parts.append(amp * np.sin(2 * np.pi * 440.0 * t))
        if idx < len(amplitudes) - 1:
            parts.append(np.zeros(int(gap_sec * sr)))
    parts.append(np.zeros(int(edge_sec * sr)))
    return write_pcm16_wav(path, np.concatenate(parts), sr)


def test_split_rejects_fewer_than_three_tokens_with_exit_2(tmp_path: Path) -> None:
    sr = 16000
    rec = write_pcm16_wav(tmp_path / "rec.wav", 0.3 * np.ones(sr), sr)
    out_dir = tmp_path / "clips"

    assert main(["split", str(rec), "--out", str(out_dir), "--text", "only"]) == 2
    assert main(["split", str(rec), "--out", str(out_dir), "--text", "one two"]) == 2
    assert not out_dir.exists()


def test_split_discards_markers_pads_fades_and_normalizes_mean_rms(tmp_path: Path) -> None:
    sr = 16000
    rec = _make_spoken_recording(tmp_path / "rec.wav", [0.2, 0.2, 0.6, 0.2], sr=sr)
    out_dir = tmp_path / "clips"

    rc = main(["split", str(rec), "--out", str(out_dir), "--text", "marker1 alpha beta marker2"])

    assert rc == 0
    alpha_path = out_dir / "alpha.wav"
    beta_path = out_dir / "beta.wav"
    assert alpha_path.exists()
    assert beta_path.exists()
    assert not (out_dir / "marker1.wav").exists()
    assert not (out_dir / "marker2.wav").exists()

    alpha, alpha_sr, alpha_ch = read_pcm16_wav(alpha_path)
    beta, beta_sr, beta_ch = read_pcm16_wav(beta_path)
    assert alpha_sr == sr and alpha_ch == 1
    assert beta_sr == sr and beta_ch == 1

    # 100 ms word + 50 ms padding on each side = ~200 ms
    assert 0.190 <= len(alpha) / sr <= 0.220
    assert 0.190 <= len(beta) / sr <= 0.220

    # 10 ms fade-in and fade-out
    assert abs(alpha[0, 0]) < 1e-4
    assert abs(alpha[-1, 0]) < 1e-4
    assert abs(beta[0, 0]) < 1e-4
    assert abs(beta[-1, 0]) < 1e-4

    # Mean-RMS normalization equalizes clip RMS
    rms_alpha = float(np.sqrt(np.mean(alpha**2)))
    rms_beta = float(np.sqrt(np.mean(beta**2)))
    assert abs(rms_alpha - rms_beta) < 1e-3
    assert rms_alpha > 0.15


def test_split_numbers_duplicates_and_warns_on_digits_and_internal_punctuation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 16000
    # 7 tokens: start, Left, right, left2, don't, left,, end
    rec = _make_spoken_recording(tmp_path / "rec.wav", [0.3] * 7, sr=sr)
    out_dir = tmp_path / "clips"

    rc = main(
        [
            "split",
            str(rec),
            "--out",
            str(out_dir),
            "--text",
            "start Left right left2 don't left, end",
        ]
    )

    assert rc == 0
    assert (out_dir / "left.wav").exists()
    assert (out_dir / "right.wav").exists()
    assert (out_dir / "left2.wav").exists()
    assert (out_dir / "don_t.wav").exists()
    assert (out_dir / "left_02.wav").exists()

    stderr = capsys.readouterr().err
    assert "left2" in stderr
    assert "don't" in stderr


def test_split_rejects_stereo_and_mismatch_without_writing_partial_clips(tmp_path: Path) -> None:
    sr = 16000
    stereo = np.zeros((sr, 2), dtype=np.float64)
    stereo[:, 0] = 0.2
    stereo[:, 1] = 0.2
    stereo_path = write_pcm16_wav(tmp_path / "stereo.wav", stereo, sr)
    out_dir = tmp_path / "clips_stereo"

    assert main(["split", str(stereo_path), "--out", str(out_dir), "--text", "a b c"]) == 1
    assert not out_dir.exists()

    # 3 segments in recording, but 4 tokens in text
    rec = _make_spoken_recording(tmp_path / "three.wav", [0.3, 0.3, 0.3], sr=sr)
    out_mismatch = tmp_path / "clips_mismatch"
    assert (
        main(
            [
                "split",
                str(rec),
                "--out",
                str(out_mismatch),
                "--text",
                "m1 one two m2",
            ]
        )
        == 1
    )
    assert not out_mismatch.exists()


def test_split_min_gap_controls_segment_merging(tmp_path: Path) -> None:
    sr = 16000
    # 3 segments with 60 ms gaps: default min-gap (0.12s) merges all 3 into 1 segment
    rec = _make_spoken_recording(tmp_path / "close.wav", [0.3, 0.3, 0.3], sr=sr, gap_sec=0.060)
    out_default = tmp_path / "out_default"
    assert (
        main(["split", str(rec), "--out", str(out_default), "--text", "m1 word m2"]) == 1
    )

    out_small = tmp_path / "out_small"
    assert (
        main(
            [
                "split",
                str(rec),
                "--out",
                str(out_small),
                "--text",
                "m1 word m2",
                "--min-gap",
                "0.04",
            ]
        )
        == 0
    )
    assert (out_small / "word.wav").exists()


def test_split_enforces_overwrite_guard_and_path_safety_for_every_clip(tmp_path: Path) -> None:
    sr = 16000
    out_dir = tmp_path / "clips"
    out_dir.mkdir()
    rec = _make_spoken_recording(out_dir / "beta.wav", [0.3, 0.3, 0.3, 0.3], sr=sr)
    original_rec_bytes = rec.read_bytes()

    # Second clip ("beta.wav") resolves to the input recording -> refused even with -f,
    # and first clip ("alpha.wav") must NOT be written.
    assert (
        main(
            [
                "split",
                str(rec),
                "--out",
                str(out_dir),
                "--text",
                "m1 alpha beta m2",
                "-f",
            ]
        )
        == 1
    )
    assert rec.read_bytes() == original_rec_bytes
    assert not (out_dir / "alpha.wav").exists()

    # Overwrite guard when a later clip already exists without -f
    rec2 = _make_spoken_recording(tmp_path / "rec2.wav", [0.3, 0.3, 0.3, 0.3], sr=sr)
    existing_dir = tmp_path / "existing"
    existing_dir.mkdir()
    sentinel = b"keep-existing"
    (existing_dir / "second.wav").write_bytes(sentinel)

    assert (
        main(
            [
                "split",
                str(rec2),
                "--out",
                str(existing_dir),
                "--text",
                "m1 first second m2",
            ]
        )
        == 1
    )
    assert not (existing_dir / "first.wav").exists()
    assert (existing_dir / "second.wav").read_bytes() == sentinel

    # With -f, both clips are written
    assert (
        main(
            [
                "split",
                str(rec2),
                "--out",
                str(existing_dir),
                "--text",
                "m1 first second m2",
                "-f",
            ]
        )
        == 0
    )
    assert (existing_dir / "first.wav").exists()
    assert (existing_dir / "second.wav").read_bytes() != sentinel
