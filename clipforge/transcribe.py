"""Step 1: speech-to-text with word-level timestamps (faster-whisper)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .models import Segment, Transcript, Word

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000


def load_audio(video: Path):
    """Decode the audio track to 16 kHz mono float32 with ffmpeg.

    (Done here instead of via PyAV so we don't depend on a specific `av` version.)
    """
    import subprocess

    import numpy as np

    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-f", "f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    if not out:
        raise RuntimeError(f"No audio track found in {video}")
    return np.frombuffer(out, np.float32)


def _device(requested: str) -> tuple[str, str]:
    if requested != "auto":
        return requested, ("float16" if requested == "cuda" else "int8")
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:  # pragma: no cover - depends on the machine
        pass
    return "cpu", "int8"


def transcribe(
    video: Path,
    model_name: str = "small",
    device: str = "auto",
    language: str | None = None,
    cache: Path | None = None,
) -> Transcript:
    """Transcribe `video`. Language is auto-detected unless `language` is given.

    Whisper covers Bosnian (bs), Croatian (hr), Serbian (sr), English and German.
    The result is cached as JSON so re-runs (e.g. after --dry-run) are instant.
    """
    if cache and cache.is_file():
        log.info("Using cached transcript %s", cache)
        return Transcript.from_dict(json.loads(cache.read_text(encoding="utf-8")))

    from faster_whisper import WhisperModel

    dev, compute_type = _device(device)
    log.info("Loading Whisper model %s on %s (%s)", model_name, dev, compute_type)
    model = WhisperModel(model_name, device=dev, compute_type=compute_type)
    seg_iter, info = model.transcribe(
        load_audio(video),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        beam_size=5,
    )
    segments: list[Segment] = []
    for s in seg_iter:
        words = [
            Word(text=w.word.strip(), start=round(w.start, 3), end=round(w.end, 3))
            for w in (s.words or [])
            if w.word.strip()
        ]
        segments.append(
            Segment(start=round(s.start, 3), end=round(s.end, 3), text=s.text.strip(), words=words)
        )
        log.debug("[%.1f-%.1f] %s", s.start, s.end, s.text)

    transcript = Transcript(
        language=info.language,
        language_probability=round(info.language_probability, 3),
        duration=round(info.duration, 3),
        segments=segments,
    )
    log.info(
        "Detected language %s (p=%.2f), %d segments",
        transcript.language,
        transcript.language_probability,
        len(segments),
    )
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(transcript.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")
    return transcript
