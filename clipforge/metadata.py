"""Step 5: per-clip metadata.json (title, description, hashtags, provenance)."""

from __future__ import annotations

import json
import re
from pathlib import Path

from .models import Highlight


def clean_hashtags(tags: list[str], limit: int = 8) -> list[str]:
    out: list[str] = []
    for t in tags:
        t = re.sub(r"[^\w]", "", t.lstrip("#"), flags=re.UNICODE)
        if t and ("#" + t).casefold() not in {x.casefold() for x in out}:
            out.append("#" + t)
    return out[:limit]


def build_metadata(h: Highlight, rank: int, source: str, language: str, credit: str | None) -> dict:
    hashtags = clean_hashtags(h.hashtags)
    description = h.description.strip()
    if credit:
        description = f"{description}\n\nCredit: {credit}".strip()
    return {
        "rank": rank,
        "title": h.title,
        "description": description,
        "hashtags": hashtags,
        "caption": f"{description}\n\n{' '.join(hashtags)}".strip(),
        "hook": h.hook,
        "virality_score": h.score,
        "reason": h.reason,
        "language": language,
        "source": {"input": source, "start": h.start, "end": h.end, "duration": round(h.duration, 3)},
        "credit": credit,
    }


def write_metadata(path: Path, meta: dict) -> None:
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
