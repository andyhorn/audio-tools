# Spec: `audio` CLI (draft)

A model-agnostic local CLI for post-processing WAV files on macOS. Consolidates post-processing that does not belong inside model-specific generators (`voice-tools` and `sfx-tools`):

- **`audio finish`** — lifted from Playbox's `tool/finish_sfx.py` (format conversion, silence trimming, DC removal, fades, optional pitch shift, loudness matching).
- **`audio split`** — migrated from `voice-tools`'s `voice split` (split a spoken recording into one clip per word using the marker convention).

`voice-tools` remains untouched until `audio-tools` is implemented and verified.

## Decisions

- **Package & install:** Package `audio-tools`, entry point `audio` (`[project.scripts] audio = "audio_tools.cli:main"`), `python -m audio_tools` also works. Build backend: `hatchling`. Installed with `uv tool install -e .`. Runtime dependency: `numpy` only. `pytest` in dev group; `requires-python >=3.10`.
- **External binaries (macOS built-in, subprocess only):**
  - `afconvert` — only when `audio finish` needs sample-rate or channel conversion.
  - `afplay` — only when `--play` is passed.
- **Exit codes:** `0` success, `1` refusal or failure (overwrite guard, path safety, bad/silent WAV, segment mismatch, missing/failing external binary), `2` usage error.
- **Overwrite guard & path safety:** Refuse to overwrite existing files without `-f` / `--force`. Even with `-f`, refuse any output path that resolves to an input file (compared by `os.path.samefile` if existing, otherwise resolved path).
- **Playback:** Off by default. Nothing plays unless `--play` is passed.

## Commands

### `audio finish INPUT --out FILE [--reference REF.wav | --rms LEVEL] [--pitch RATIO] [--rate HZ] [--mono] [--play] [-f]`

Post-processes a WAV file into a ready-to-use clip.

- **Format handling:**
  - Preserves `INPUT`'s sample rate and channel count by default (e.g. 44,100 Hz stereo 16-bit WAV from Stable Audio).
  - If `--rate HZ` and/or `--mono` are passed and differ from `INPUT`, converts via `afconvert -f WAVE -d LEI16@<rate> -c <channels>` in a scratch directory before DSP.
  - Requires 16-bit PCM WAV (mono or stereo) after conversion; rejects other formats with exit 1.
- **DSP pipeline** (generalized from Playbox's `tool/finish_sfx.py` for mono/stereo and arbitrary sample rates):
  1. **Trim:** Find frames where `max(abs(channel))` exceeds `-45 dB` of peak; keep `5 ms` pre-roll and `30 ms` tail. Stereo channels stay frame-aligned. Exit 1 if silent.
  2. **DC offset removal:** Subtract per-channel mean.
  3. **Pitch shift** (if `--pitch != 1.0`): Linear-interpolation resample per channel (`> 1` raises pitch / shortens clip; `< 1` lowers pitch / lengthens clip).
  4. **Fade:** `4 ms` linear fade-in, `20 ms` cosine fade-out (capped at `len // 4`), applied identically across channels.
  5. **Loudness match** (optional; `--reference` and `--rms` are mutually exclusive):
     - Target active RMS is `active_rms(REF.wav)` (20 ms windows within `-40 dB` of loudest window, using `REF.wav`'s own sample rate) or `--rms LEVEL`.
     - Binary-search (24 iterations) a single shared gain `g` under a soft ceiling `0.9 * tanh(g * x / 0.9)`, driving at most `2.2×` past `0.9 / peak`.
     - **Open question:** When neither `--reference` nor `--rms` is passed, should `audio finish` skip loudness matching or default to a target like `--rms 0.25`?
- **Output & summary:** Write atomically via temp file in `FILE.parent` + `os.replace`. Print a summary line with duration, sample rate, channels, peak, and active RMS (plus reference RMS if matched).
- **Guards:** Refuse if `FILE` exists without `-f`; refuse even with `-f` if `FILE` resolves to `INPUT` or `REF`.

### `audio split RECORDING --out DIR --text T [--min-gap 0.12] [-f]`

Migrated from `voice-tools` (`docs/specs/voice-cli.md`):

- Splits a mono 16-bit WAV recording of a line into one clip per word.
- First and last tokens of `--text` are throwaway markers (at least 3 tokens required; exit 2 otherwise).
- Tokenization, warnings on digits/internal punctuation, duplicate numbering (`left.wav`, `left_02.wav`), 10 ms frame RMS detection, 50 ms padding, 10 ms fades, mean-RMS normalization, overwrite guards, and path safety match `voice split`.
- Once `audio split` is live, `voice-tools` can either deprecate/remove `voice split` (and `voice speak --split-to`) or delegate to it.

## Proposed Layout

```
pyproject.toml
README.md
GLOSSARY.md
docs/
  specs/audio-cli.md
src/audio_tools/
  __init__.py        # AudioToolsError
  __main__.py        # python -m audio_tools
  cli.py
  finish.py          # afconvert + trim/DC/pitch/fade/loudness DSP
  split.py           # word segmentation & clip writing
  tokens.py          # split-line tokenization
tests/
  conftest.py        # fake afconvert and afplay on PATH
  test_validation.py
  test_finish.py
  test_split.py
  test_entry_points.py
```
