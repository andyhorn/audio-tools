"""CLI dispatcher for audio-tools."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from audio_tools import AudioToolsError
from audio_tools.finish import finish_clip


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
        "-f",
        "--force",
        action="store_true",
        help="Overwrite an existing output file.",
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
                force=args.force,
                reference_path=args.reference,
                target_rms=args.rms,
            )
            print(result.format_summary())
    except AudioToolsError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
