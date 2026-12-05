# clipforge

Turn a long horizontal video into short vertical clips for TikTok, Instagram Reels and YouTube Shorts.

```
clipforge talk.mp4 --credit "Jane Doe"
clipforge "https://www.youtube.com/watch?v=..." --count 5 --credit "Jane Doe"
clipforge talk.mp4 --dry-run          # only print the chosen highlights
```

Output:

```
out/<video-name>/
  clip_01.mp4              1080x1920, H.264 + AAC, 30 fps (best clip first)
  clip_01.metadata.json    title, description, hashtags, hook, score, source timestamps
  clip_02.mp4
  ...
```

## Pipeline

| Step | What happens | Tech |
|---|---|---|
| 0. Input | Local file, or a URL downloaded with yt-dlp | `yt-dlp` |
| 1. Transcribe | Word-level timestamps; language auto-detected (Bosnian, Croatian, Serbian, English, German, ...) | `faster-whisper` |
| 2. Highlights | Claude reads the timestamped transcript and returns the best moments as JSON: start, end, hook line, title, virality score 1-10, reason, description, hashtags, emphasis words. clipforge then enforces the rules locally: it snaps to word boundaries, extends to a complete sentence, enforces the 30-90 s length, removes overlaps (higher score wins), drops anything below `--min-score`, and keeps the top `--count` | Claude API (`claude-opus-5-5`, structured JSON output) |
| 3. Cut + reframe | 9:16 crop that follows the active speaker. Faces come from MediaPipe (with an OpenCV fallback); the active speaker is picked by mouth movement, with hysteresis, smoothed camera moves, and hard cuts when the speaker changes. When no face is visible, it falls back to a blurred-background fit | FFmpeg, MediaPipe, OpenCV |
| 4. Render | Big bold word-by-word captions with the current word highlighted, kept inside platform safe margins. Also: punch-in zooms on emphasized words, quick zoom/blur/flash transitions on cuts, an animated title card, the credit line, and whoosh/pop sound effects | Remotion |
| 5. Export | MP4 (H.264/AAC, 30 fps) + `metadata.json` per clip | Remotion / FFmpeg |

The video is never mirrored, flipped, or otherwise altered to disguise its source. `--credit` adds a visible attribution line instead, and it is also added to each clip's description.

## Setup

Requirements: Python 3.10+, Node.js 18+ and FFmpeg (`ffmpeg`/`ffprobe` on `PATH`).

```bash
git clone <this repo> clipforge && cd clipforge

# Python pipeline
python -m venv .venv && source .venv/bin/activate
pip install -e .            # add [dev] for pytest

# Remotion renderer
(cd remotion && npm install)

# Config
cp .env.example .env        # then put your key in ANTHROPIC_API_KEY
```

On Linux, MediaPipe needs the EGL/GLES libraries: `sudo apt-get install libegl1 libgles2`. Without them clipforge logs a warning and falls back to OpenCV's face detector.

On first use, the Whisper model (`small` by default, about 500 MB) is downloaded from Hugging Face, and so is MediaPipe's face model (about 230 KB, from Google). Remotion downloads its own headless Chrome unless you point `CLIPFORGE_BROWSER` at one.

### Configuration (`.env`)

| Variable | Default | |
|---|---|---|
| `ANTHROPIC_API_KEY` | (required) | Used for highlight selection |
| `CLIPFORGE_MODEL` | `claude-opus-5-5` | Claude model |
| `CLIPFORGE_WHISPER_MODEL` | `small` | `tiny` / `base` / `small` / `medium` / `large-v3`. Use `medium` or `large-v3` for the best Bosnian/German accuracy |
| `CLIPFORGE_WHISPER_DEVICE` | `auto` | `cpu` / `cuda` |
| `CLIPFORGE_BROWSER` | (unset) | Path to Chrome / chrome-headless-shell for Remotion |

## Usage

```
clipforge INPUT [--credit NAME] [--count N] [--min-score S] [--dry-run]
                [--highlights FILE] [--language CODE] [--whisper-model NAME]
                [--out DIR] [--work DIR] [-v]
```

* `--count` (default 10): the maximum number of clips. You may get fewer: the model is told quality beats quantity, and weak moments are dropped.
* `--min-score` (default 5): drops highlights scored below this.
* `--dry-run`: transcribe, select, print the highlights, and save them to `work/<name>/highlights.json`. Nothing is rendered.
* `--highlights FILE`: render from a highlights JSON (for example, the saved one after you tweak titles or timings) without calling Claude again. The same rules (snapping, 30-90 s, no overlaps) are still applied.
* `--language bs|hr|sr|en|de|...`: skips auto-detection. Useful for short or mixed-language videos.

Transcripts are cached in `work/<name>/`, so a `--dry-run` followed by a real run only transcribes once.

## Sound effects

clipforge only uses sound effects from `./assets/sfx` and never downloads audio. The bundled `whoosh.wav`, `whoosh_out.wav` and `pop.wav` are synthesized from noise and sine waves by `scripts/make_sfx.py`, so they are original and CC0. To use your own, replace the files (same names) with audio you have the rights to.

## Development

```bash
pytest                                  # unit tests (no models / network needed)
(cd remotion && npx tsc --noEmit)       # type-check the Remotion project
```

`scripts/make_sample.py PHOTO.jpg samples/sample_podcast.mp4` builds a synthetic ~2.5-minute horizontal test video (TTS speech, a photo with camera moves, text slides). `samples/test_highlights.json` is a hand-written highlights file for exercising cutting and rendering without an API key:

```bash
clipforge samples/sample_podcast.mp4 --highlights samples/test_highlights.json --credit "The Focus Show"
```

### Layout

```
clipforge/          Python pipeline (cli, ingest, transcribe, highlights, reframe, render, metadata)
remotion/           Remotion project (src/Clip.tsx = captions/zooms/transitions/SFX; render.mjs)
assets/sfx/         royalty-free sound effects (generated)
scripts/            make_sfx.py, make_sample.py
tests/              pytest suite
```
