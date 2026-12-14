"""CLI dispatcher for audio-tools."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from audio_tools import AudioToolsError, AudioToolsUsageError
from audio_tools.finish import finish_clip
from audio_tools.split import split_recording


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level `audio` argument parser."""
    parser = argparse.ArgumentParser(
        prog="audio",
        description="Model-agnostic local CLI for post-processing WAV files.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    finish_parser = subparsers.add_parser(
        "finish",
        help="Post-process a WAV file into a ready-to-use clip.",
    )
    finish_parser.add_argument("input", type=Path, help="Input WAV file path.")
    finish_parser.add_argument("--out", required=True, type=Path, help="Output WAV file path.")
    loudness_group = finish_parser.add_mutually_exclusive_group()
    loudness_group.add_argument(
        "--reference",
        type=Path,
        default=None,
        metavar="REF.wav",
        help="Reference cue WAV whose active RMS sets the target loudness.",
    )
    loudness_group.add_argument(
        "--rms",
        type=float,
        default=None,
        metavar="LEVEL",
        help="Target active RMS level for loudness matching.",
    )
    finish_parser.add_argument(
        "--rate",
        type=int,
        default=None,
        help="Target sample rate in Hz (converts via afconvert if different from input).",
    )
    finish_parser.add_argument(
        "--mono",
        action="store_true",
        help="Convert stereo input to mono via afconvert.",
    )
    finish_parser.add_argument(
        "--pitch",
        type=float,
        default=1.0,
        help="Pitch shift ratio via linear-interpolation resampling (>1 raises, <1 lowers).",
    )
    finish_parser.add_argument(
        "--play",
        action="store_true",
        help="Play the finished output clip via afplay.",
    )
    finish_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite an existing output file.",
    )

    split_parser = subparsers.add_parser(
        "split",
        help="Split a spoken mono WAV recording into one clip per word.",
    )
    split_parser.add_argument("recording", type=Path, help="Input mono WAV recording.")
    split_parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    split_parser.add_argument("--text", required=True, help="Spoken line with markers.")
    split_parser.add_argument(
        "--min-gap",
        type=float,
        default=0.12,
        help="Minimum silence gap in seconds between words (default: 0.12).",
    )
    split_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Overwrite existing output files.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the `audio` CLI and return an exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "finish":
            result = finish_clip(
                args.input,
                args.out,
                rate=args.rate,
                mono=args.mono,
                pitch=args.pitch,
                play=args.play,
                force=args.force,
                reference_path=args.reference,
                target_rms=args.rms,
            )
            print(result.format_summary())
        elif args.command == "split":
            result = split_recording(
                args.recording,
                args.out,
                text=args.text,
                min_gap=args.min_gap,
                force=args.force,
            )
            for warning in result.warnings:
                print(f"warning: {warning}", file=sys.stderr)
            print(result.format_summary())
    except AudioToolsUsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except AudioToolsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
