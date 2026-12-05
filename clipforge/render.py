"""Step 4: render captions, zooms, transitions and SFX with Remotion."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from .config import FPS, Config
from .models import Highlight, Word

log = logging.getLogger(__name__)

SFX_NAMES = {"whoosh": "whoosh.wav", "whooshOut": "whoosh_out.wav", "pop": "pop.wav"}


def _norm(s: str) -> str:
    return re.sub(r"[^\w]+", "", s.casefold(), flags=re.UNICODE)


def clip_words(words: list[Word], h: Highlight) -> list[dict]:
    """Words inside the clip, re-timed relative to the clip start, with emphasis flags."""
    emph = {_norm(e) for e in h.emphasis_words if _norm(e)}
    out = []
    for w in words:
        if w.end <= h.start or w.start >= h.end:
            continue
        out.append({
            "text": w.text,
            "start": round(max(0.0, w.start - h.start), 3),
            "end": round(min(h.duration, w.end - h.start), 3),
            "emphasis": _norm(w.text) in emph,
        })
    return out


@dataclass
class RenderItem:
    highlight: Highlight
    base_video: Path  # reframed 1080x1920 clip
    cuts: list[float]
    out: Path


def render_clips(items: list[RenderItem], words: list[Word], credit: str | None,
                 cfg: Config, work: Path) -> None:
    if not items:
        return
    public = work / "public"
    public.mkdir(parents=True, exist_ok=True)

    # Sound effects come only from ./assets/sfx (royalty-free, bundled with the repo).
    sfx: dict[str, str | None] = {}
    for key, name in SFX_NAMES.items():
        src = cfg.sfx_dir / name
        if src.is_file():
            shutil.copy2(src, public / name)
            sfx[key] = name
        else:
            log.warning("Sound effect %s missing; rendering without it", src)
            sfx[key] = None

    clips = []
    for it in items:
        name = it.base_video.name
        if it.base_video.parent.resolve() != public.resolve():
            shutil.copy2(it.base_video, public / name)
        clips.append({
            "out": str(it.out.resolve()),
            "props": {
                "video": name,
                "durationInFrames": int(round(it.highlight.duration * FPS)),
                "words": clip_words(words, it.highlight),
                "cuts": [round(c, 3) for c in it.cuts],
                "title": it.highlight.title or None,
                "credit": credit,
                "sfx": sfx,
            },
        })
    job = {"publicDir": str(public.resolve()), "browserExecutable": cfg.browser_executable, "clips": clips}
    job_path = work / "render_job.json"
    job_path.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")

    if not (cfg.remotion_dir / "node_modules").is_dir():
        raise RuntimeError(f"Remotion dependencies missing: run `npm install` in {cfg.remotion_dir}")
    log.info("Rendering %d clip(s) with Remotion", len(clips))
    subprocess.run(["node", "render.mjs", str(job_path.resolve())], cwd=cfg.remotion_dir, check=True)
