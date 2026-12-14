"""Tokenization and duplicate-word naming for `audio split`."""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

from audio_tools import AudioToolsUsageError


@dataclass(frozen=True)
class TokenizedLine:
    """Parsed spoken line with throwaway markers and target clip filenames."""

    total_tokens: int
    filenames: list[str]
    warnings: list[str]


def tokenize_line(text: str) -> TokenizedLine:
    """Tokenize a spoken line, discarding first and last throwaway markers."""
    raw_tokens = text.split()
    if len(raw_tokens) < 3:
        raise AudioToolsUsageError(
            "At least 3 tokens are required (first and last are throwaway markers)."
        )

    filenames: list[str] = []
    warnings: list[str] = []
    counts: dict[str, int] = {}

    for raw in raw_tokens[1:-1]:
        cleaned = raw.strip(string.punctuation)
        if not cleaned:
            raise AudioToolsUsageError(
                f"Token {raw!r} contains no alphanumeric characters."
            )

        if any(ch.isdigit() for ch in cleaned):
            warnings.append(f"Token {raw!r} contains digits.")
        if any(not ch.isalnum() for ch in cleaned):
            warnings.append(f"Token {raw!r} contains internal punctuation.")

        stem = re.sub(r"[^a-z0-9]+", "_", cleaned.lower()).strip("_")
        if not stem:
            raise AudioToolsUsageError(
                f"Token {raw!r} produced an empty filename stem."
            )

        count = counts.get(stem, 0) + 1
        counts[stem] = count
        filename = f"{stem}.wav" if count == 1 else f"{stem}_{count:02d}.wav"
        filenames.append(filename)

    return TokenizedLine(
        total_tokens=len(raw_tokens),
        filenames=filenames,
        warnings=warnings,
    )
