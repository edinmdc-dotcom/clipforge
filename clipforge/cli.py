"""clipforge command-line interface."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
from pathlib import Path

from . import __version__
from .config import Config
from .highlights import finalize, select_highlights
from .ingest import is_url, resolve_input, slugify
from .models import Highlight
from .transcribe import transcribe

log = logging.getLogger("clipforge")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="clipforge",
        description="Turn a long horizontal video into short vertical clips (TikTok / Reels / Shorts).",
    )
    p.add_argument("input", help="local video file or URL (URLs are downloaded with yt-dlp)")
    p.add_argument("--credit", help='creator credit burned into each clip, e.g. --credit "Jane Doe"')
    p.add_argument("--count", type=int, default=10, help="maximum number of clips to export (default 10)")
    p.add_argument("--min-score", type=int, default=5,
                   help="drop highlights with a virality score below this (1-10, default 5)")
    p.add_argument("--dry-run", action="store_true", help="only transcribe + print the chosen highlights")
    p.add_argument("--highlights", type=Path,
                   help="use highlights from a JSON file (e.g. an edited highlights.json) instead of Claude")
    p.add_argument("--language", help="force the transcription language (e.g. bs, en, de); default: auto")
    p.add_argument("--whisper-model", help="faster-whisper model (tiny/base/small/medium/large-v3)")
    p.add_argument("--out", type=Path, default=Path("out"), help="output root (default ./out)")
    p.add_argument("--work", type=Path, default=Path("work"), help="cache/work root (default ./work)")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("--version", action="version", version=f"clipforge {__version__}")
    return p


def load_highlights_file(path: Path) -> list[Highlight]:
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["highlights"] if isinstance(data, dict) else data
    fields = Highlight.__dataclass_fields__
    return [Highlight(**{k: v for k, v in item.items() if k in fields}) for item in items]


def print_highlights(highlights: list[Highlight]) -> None:
    if not highlights:
        print("\nNo highlights met the bar.")
        return
    print(f"\nSelected {len(highlights)} highlight(s):\n")
    for i, h in enumerate(highlights, 1):
        print(f"  #{i:02d}  [{_ts(h.start)} - {_ts(h.end)}]  {h.duration:4.1f}s  score {h.score}/10")
        print(f"       Title : {h.title}")
        print(f"       Hook  : {h.hook}")
        print(f"       Why   : {h.reason}")
        if h.hashtags:
            print(f"       Tags  : {' '.join(h.hashtags)}")
        print()


def _ts(s: float) -> str:
    m, sec = divmod(s, 60)
    return f"{int(m):02d}:{sec:05.2f}"


def run(args: argparse.Namespace) -> int:
    cfg = Config.load()
    if args.whisper_model:
        cfg.whisper_model = args.whisper_model
    if not 1 <= args.count <= 50:
        raise SystemExit("--count must be between 1 and 50")

    t0 = time.time()
    video = resolve_input(args.input, args.work / "_downloads")
    name = slugify(video.stem)
    work = args.work / name
    work.mkdir(parents=True, exist_ok=True)
    log.info("Input: %s", video)

    # 1. Transcribe
    cache = work / f"transcript.{cfg.whisper_model}.{args.language or 'auto'}.json"
    transcript = transcribe(video, cfg.whisper_model, cfg.whisper_device, args.language, cache)
    print(f"Language: {transcript.language} (p={transcript.language_probability:.2f}), "
          f"duration {transcript.duration:.0f}s, {len(transcript.words)} words")

    # 2. Highlights
    if args.highlights:
        highlights = finalize(load_highlights_file(args.highlights), transcript, args.count, args.min_score)
    else:
        try:
            highlights = select_highlights(transcript, args.count, cfg.anthropic_model, args.min_score)
        except Exception as exc:
            if type(exc).__name__ == "AuthenticationError" or "api_key" in str(exc).lower():
                raise SystemExit(
                    "Claude API authentication failed. Set ANTHROPIC_API_KEY in .env "
                    "(see .env.example)."
                ) from exc
            raise
    (work / "highlights.json").write_text(
        json.dumps({"highlights": [h.to_dict() for h in highlights]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print_highlights(highlights)
    if args.dry_run or not highlights:
        print(f"Highlights saved to {work / 'highlights.json'}")
        return 0

    # 3. Cut + reframe
    from .metadata import build_metadata, write_metadata
    from .reframe import FaceDetector, reframe_clip
    from .render import RenderItem, render_clips

    out_dir = args.out / name
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("clip_*"):
        old.unlink()
    public = work / "public"
    if public.exists():
        shutil.rmtree(public)
    public.mkdir(parents=True)

    detector = FaceDetector(cfg.models_dir)
    items: list[RenderItem] = []
    for i, h in enumerate(highlights, 1):
        print(f"[{i}/{len(highlights)}] Reframing {_ts(h.start)}-{_ts(h.end)}: {h.title}")
        base = public / f"base_{i:02d}.mp4"
        plan = reframe_clip(video, h.start, h.end, base, detector)
        items.append(RenderItem(h, base, plan.cuts, out_dir / f"clip_{i:02d}.mp4"))
    detector.close()

    # 4. Render with Remotion
    render_clips(items, transcript.words, args.credit, cfg, work)

    # 5. Metadata
    source = args.input if is_url(args.input) else video.name
    for i, it in enumerate(items, 1):
        meta = build_metadata(it.highlight, i, source, transcript.language, args.credit)
        write_metadata(out_dir / f"clip_{i:02d}.metadata.json", meta)

    print(f"\nDone in {time.time() - t0:.0f}s -> {out_dir}/")
    for it in items:
        print(f"  {it.out.name}  ({it.highlight.duration:.0f}s, score {it.highlight.score})  {it.highlight.title}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpx2", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    try:
        return run(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
