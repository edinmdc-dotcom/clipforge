"""Step 2: pick the best moments with the Claude API, then enforce the rules locally.

Claude proposes candidates (start, end, hook, title, score, reason, ...). We never
trust the timestamps blindly: every candidate is snapped to word boundaries,
extended to a complete sentence when possible, checked against the 30-90 s rule,
de-overlapped (higher score wins) and ranked.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .config import MAX_CLIP_S, MIN_CLIP_S
from .models import Highlight, Transcript, Word

log = logging.getLogger(__name__)

SENTENCE_END = (".", "!", "?", "…", "。", "!", "?")
LEAD_IN_S = 0.15  # start slightly before the first word
TAIL_S = 0.35  # let the last word breathe


class _Candidate(BaseModel):
    start: float
    end: float
    hook: str
    title: str
    score: int = Field(ge=1, le=10)
    reason: str
    description: str
    hashtags: list[str]
    emphasis_words: list[str]


class _Response(BaseModel):
    highlights: list[_Candidate]


# JSON schema for structured outputs (kept to the subset the API accepts).
RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "highlights": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "start": {"type": "number", "description": "Clip start in seconds"},
                    "end": {"type": "number", "description": "Clip end in seconds"},
                    "hook": {"type": "string", "description": "The exact opening line"},
                    "title": {"type": "string"},
                    "score": {"type": "integer", "description": "Virality score 1-10"},
                    "reason": {"type": "string"},
                    "description": {"type": "string"},
                    "hashtags": {"type": "array", "items": {"type": "string"}},
                    "emphasis_words": {"type": "array", "items": {"type": "string"}},
                },
                "required": [
                    "start",
                    "end",
                    "hook",
                    "title",
                    "score",
                    "reason",
                    "description",
                    "hashtags",
                    "emphasis_words",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["highlights"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = """\
You are a senior short-form video editor. You find the moments in a long video \
that will perform best as standalone vertical clips on TikTok, Instagram Reels \
and YouTube Shorts.

Rules for every clip:
- Length between {min_s:.0f} and {max_s:.0f} seconds.
- It must open on a strong hook: the first sentence alone should make a viewer \
stop scrolling (a bold claim, a surprising fact, a question, conflict, emotion). \
Never start mid-sentence or on filler ("so", "um", "and").
- It must end on a complete thought: the point lands, the story resolves or the \
punchline is delivered. Never end mid-sentence.
- It must make sense without the rest of the video.
- Clips must not overlap each other.

Quality over quantity: return at most {count} clips, and fewer if fewer moments \
genuinely meet the bar. A mediocre clip is worse than no clip. Score honestly: \
10 = exceptional, 7 = solid, 5 or below = probably not worth posting.

For each clip give:
- start / end: seconds, taken from the transcript timestamps (start at the \
beginning of the hook sentence, end at the end of the closing sentence).
- hook: the exact opening line as spoken.
- title: a short, punchy on-screen / post title.
- score: integer 1-10 virality score.
- reason: one or two sentences on why it works.
- description: a 1-2 sentence post caption.
- hashtags: 3-6 relevant hashtags, each starting with #.
- emphasis_words: 3-8 single words, spelled exactly as in the transcript, that \
deserve visual emphasis (key nouns, numbers, punchlines).

Write hook, emphasis_words in the transcript's language. Write title, \
description and hashtags in the transcript's language too (detected language: \
{language})."""


def format_transcript(transcript: Transcript) -> str:
    """Compact, timestamped transcript for the prompt."""
    lines = [f"[{s.start:.1f}-{s.end:.1f}] {s.text}" for s in transcript.segments if s.text]
    return "\n".join(lines)


def request_highlights(
    transcript: Transcript,
    count: int,
    model: str,
    client: Any | None = None,
) -> list[Highlight]:
    """Ask Claude for candidate highlights. Returns raw (unvalidated-timing) candidates."""
    import anthropic

    client = client or anthropic.Anthropic()
    system = SYSTEM_PROMPT.format(
        min_s=MIN_CLIP_S, max_s=MAX_CLIP_S, count=count, language=transcript.language
    )
    user = (
        f"Video duration: {transcript.duration:.1f} s. Transcript with "
        f"[start-end] timestamps in seconds:\n\n<transcript>\n"
        f"{format_transcript(transcript)}\n</transcript>\n\n"
        f"Return up to {count} clips, best first."
    )
    response = client.beta.messages.create(
        model=model,
        max_tokens=16000,
        system=system,
        messages=[{"role": "user", "content": user}],
        thinking={"type": "adaptive"},
        output_config={
            "effort": "high",
            "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA},
        },
        # On a policy decline, let the API re-run on a fallback model in the same call.
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("Claude declined to select highlights for this transcript.")
    if response.stop_reason == "max_tokens":
        raise RuntimeError("Highlight response was truncated (max_tokens).")

    text = "".join(b.text for b in response.content if getattr(b, "type", None) == "text")
    return parse_highlights(text)


def parse_highlights(text: str) -> list[Highlight]:
    try:
        parsed = _Response.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise RuntimeError(f"Could not parse highlight JSON from Claude: {exc}") from exc
    return [Highlight(**c.model_dump()) for c in parsed.highlights]


# --------------------------------------------------------------------------- #
# Local enforcement of the rules
# --------------------------------------------------------------------------- #


def _ends_sentence(word: Word) -> bool:
    return word.text.rstrip("\"'”’»)").endswith(SENTENCE_END)


def snap_to_words(h: Highlight, words: list[Word], duration: float) -> Highlight | None:
    """Align a candidate to word boundaries and complete sentences.

    Returns None when the result cannot satisfy the 30-90 s rule.
    """
    if not words:
        return None
    # First word: the one whose start is closest to the proposed start.
    i0 = min(range(len(words)), key=lambda i: abs(words[i].start - h.start))
    # Last word: the one whose end is closest to the proposed end (not before i0).
    i1 = min(range(i0, len(words)), key=lambda i: abs(words[i].end - h.end))

    # Prefer ending on a sentence boundary: look a little forward, then backward.
    if not _ends_sentence(words[i1]):
        fwd = next(
            (
                j
                for j in range(i1 + 1, len(words))
                if words[j].end - words[i0].start <= MAX_CLIP_S
                and words[j].end - words[i1].end <= 8.0
                and _ends_sentence(words[j])
            ),
            None,
        )
        back = next(
            (
                j
                for j in range(i1 - 1, i0, -1)
                if words[j].end - words[i0].start >= MIN_CLIP_S
                and words[i1].end - words[j].end <= 8.0
                and _ends_sentence(words[j])
            ),
            None,
        )
        if fwd is not None:
            i1 = fwd
        elif back is not None:
            i1 = back

    # Too long: cut back to the latest sentence end that fits.
    while words[i1].end - words[i0].start > MAX_CLIP_S - TAIL_S - LEAD_IN_S:
        cands = [
            j
            for j in range(i0, i1)
            if _ends_sentence(words[j])
            and words[j].end - words[i0].start <= MAX_CLIP_S - TAIL_S - LEAD_IN_S
        ]
        if not cands:
            return None
        i1 = cands[-1]

    start = max(0.0, words[i0].start - LEAD_IN_S)
    end = min(duration, words[i1].end + TAIL_S)
    if end - start < MIN_CLIP_S:
        return None
    return Highlight(**{**h.to_dict(), "start": round(start, 3), "end": round(end, 3)})


def remove_overlaps(highlights: list[Highlight]) -> list[Highlight]:
    """Greedy: keep higher-scored clips, drop any clip overlapping one already kept."""
    kept: list[Highlight] = []
    for h in sorted(highlights, key=lambda x: (-x.score, x.start)):
        if all(h.end <= k.start or h.start >= k.end for k in kept):
            kept.append(h)
    return kept


def finalize(
    candidates: list[Highlight],
    transcript: Transcript,
    count: int,
    min_score: int = 1,
) -> list[Highlight]:
    """Snap, validate, de-overlap, rank by score and keep the top `count`."""
    words = transcript.words
    snapped = []
    for c in candidates:
        s = snap_to_words(c, words, transcript.duration)
        if s is None:
            log.info("Dropping %r (%.0f-%.0fs): can't satisfy 30-90s rule", c.title, c.start, c.end)
        elif s.score < min_score:
            log.info("Dropping %r: score %d < %d", c.title, s.score, min_score)
        else:
            snapped.append(s)
    ranked = sorted(remove_overlaps(snapped), key=lambda x: (-x.score, x.start))
    return ranked[:count]


def select_highlights(
    transcript: Transcript,
    count: int,
    model: str,
    min_score: int = 1,
    client: Any | None = None,
) -> list[Highlight]:
    if not transcript.words:
        raise RuntimeError("Transcript is empty: no speech detected.")
    # Ask for a few extra candidates so local filtering still leaves `count`.
    candidates = request_highlights(transcript, count + max(2, count // 2), model, client)
    return finalize(candidates, transcript, count, min_score)
