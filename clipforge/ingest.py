"""Resolve the input: a local file, or a URL downloaded with yt-dlp."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlparse


def is_url(source: str) -> bool:
    return urlparse(source).scheme in ("http", "https")


def slugify(name: str) -> str:
    name = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
    return name[:80] or "video"


def resolve_input(source: str, download_dir: Path) -> Path:
    """Return a local path for `source`, downloading it first if it is a URL."""
    if not is_url(source):
        path = Path(source).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Input video not found: {path}")
        return path

    import yt_dlp  # imported lazily: only needed for URLs

    download_dir.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(download_dir / "%(title).80s [%(id)s].%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=True)
        path = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
    if not path.is_file():
        raise RuntimeError(f"yt-dlp did not produce the expected file: {path}")
    return path
