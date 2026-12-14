# audio-tools

Model-agnostic local CLI (`audio`) for post-processing WAV files on macOS: **finish** raw clips into ready-to-use assets and **split** spoken recordings into word clips.

Requires Python `>=3.10` and macOS built-in `afconvert` / `afplay` (invoked only when format conversion or `--play` is requested).

## Installation

With `uv`:

```bash
uv tool install -e .
```

Or with `pip` in a virtual environment:

```bash
pip install -e .
```

Both `audio` and `python -m audio_tools` are available after installation.

## Commands

### `audio finish`

Finish a raw WAV clip (optional format conversion, silence trimming, DC offset removal, fades, optional pitch shift, and optional loudness matching) into a 16-bit PCM WAV.

```bash
audio finish INPUT --out FILE [options]
```

Options:

- `--out FILE` (required): Output WAV file path.
- `--reference REF.wav`: Reference cue WAV whose active RMS sets the target loudness (mutually exclusive with `--rms`).
- `--rms LEVEL`: Target active RMS level for loudness matching (mutually exclusive with `--reference`).
- `--rate HZ`: Target sample rate in Hz (converts via `afconvert` if different from input).
- `--mono`: Convert stereo input to mono via `afconvert`.
- `--pitch RATIO`: Pitch shift ratio via linear-interpolation resampling (`> 1` raises pitch / shortens clip; `< 1` lowers pitch / lengthens clip; default `1.0`).
- `--play`: Play the finished output clip via `afplay`.
- `-f`, `--force`: Overwrite an existing output file (still refuses if `--out` resolves to `INPUT` or `REF.wav`).

### `audio split`

Split a mono 16-bit PCM WAV recording of a spoken **line** into one normalized clip per word. The first and last words of `--text` are throwaway **markers** that absorb edge artifacts and are discarded.

```bash
audio split RECORDING --out DIR --text "marker hello world marker" [options]
```

Options:

- `--out DIR` (required): Output directory for word clips.
- `--text T` (required): Spoken line including leading and trailing markers (at least 3 tokens).
- `--min-gap SECONDS`: Minimum silence gap between words in seconds (default `0.12`).
- `-f`, `--force`: Overwrite existing output files (still refuses if any clip path resolves to `RECORDING`).

## Exit Codes

- `0`: Success.
- `1`: Refusal or runtime failure (overwrite guard, path collision with an input, invalid/silent WAV, segment count mismatch, or missing/failing `afconvert` / `afplay`).
- `2`: Usage error (invalid CLI arguments, mutually exclusive flags, non-positive/non-finite numeric flags, or fewer than 3 tokens in `audio split --text`).
