import json
from types import SimpleNamespace

import pytest

from clipforge.config import MAX_CLIP_S, MIN_CLIP_S
from clipforge.highlights import (
    RESPONSE_SCHEMA,
    finalize,
    format_transcript,
    parse_highlights,
    remove_overlaps,
    select_highlights,
    snap_to_words,
)
from clipforge.models import Highlight


def hl(start, end, score=8, title="t"):
    return Highlight(start=start, end=end, hook="h", title=title, score=score, reason="r")


def test_snap_aligns_to_word_and_sentence_boundaries(transcript):
    words = transcript.words
    out = snap_to_words(hl(10.1, 52.0), words, transcript.duration)
    assert out is not None
    assert MIN_CLIP_S <= out.duration <= MAX_CLIP_S
    # starts just before a word start
    assert any(abs(out.start + 0.15 - w.start) < 1e-6 for w in words)
    # ends just after a sentence-final word
    last = max((w for w in words if w.end <= out.end), key=lambda w: w.end)
    assert last.text.endswith(".")


def test_snap_rejects_too_short(transcript):
    assert snap_to_words(hl(0, 12), transcript.words, transcript.duration) is None


def test_snap_trims_too_long_to_sentence(transcript):
    out = snap_to_words(hl(0, 150), transcript.words, transcript.duration)
    assert out is not None and out.duration <= MAX_CLIP_S


def test_remove_overlaps_keeps_higher_score():
    a, b, c = hl(0, 40, 9, "a"), hl(30, 70, 7, "b"), hl(80, 120, 6, "c")
    kept = remove_overlaps([b, a, c])
    assert [k.title for k in kept] == ["a", "c"]


def test_finalize_ranks_filters_and_limits(transcript):
    cands = [hl(0, 40, 6, "low"), hl(50, 95, 9, "top"), hl(100, 140, 3, "bad"), hl(150, 190, 8, "mid")]
    out = finalize(cands, transcript, count=2, min_score=5)
    assert [h.title for h in out] == ["top", "mid"]
    for a in out:
        for b in out:
            if a is not b:
                assert a.end <= b.start or a.start >= b.end


def test_parse_highlights_roundtrip():
    payload = {"highlights": [{
        "start": 1, "end": 40, "hook": "Hook!", "title": "T", "score": 8, "reason": "r",
        "description": "d", "hashtags": ["#a"], "emphasis_words": ["x"],
    }]}
    out = parse_highlights(json.dumps(payload))
    assert out[0].hook == "Hook!" and out[0].hashtags == ["#a"]


def test_parse_highlights_rejects_bad_score():
    payload = {"highlights": [{
        "start": 1, "end": 40, "hook": "h", "title": "T", "score": 42, "reason": "r",
        "description": "d", "hashtags": [], "emphasis_words": [],
    }]}
    with pytest.raises(RuntimeError):
        parse_highlights(json.dumps(payload))


def test_format_transcript(transcript):
    text = format_transcript(transcript)
    assert text.splitlines()[0].startswith("[0.0-")


def test_schema_is_strict():
    item = RESPONSE_SCHEMA["properties"]["highlights"]["items"]
    assert item["additionalProperties"] is False
    assert set(item["required"]) == set(item["properties"])


class FakeClient:
    """Stands in for anthropic.Anthropic() and records the request."""

    def __init__(self, payload, stop_reason="end_turn"):
        self.calls = []
        text = json.dumps(payload)
        resp = SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)])
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: self.calls.append(kw) or resp))


def test_select_highlights_request_shape(transcript):
    payload = {"highlights": [{
        "start": 50, "end": 95, "hook": "h", "title": "T", "score": 9, "reason": "r",
        "description": "d", "hashtags": ["#x"], "emphasis_words": ["w5_3"],
    }]}
    client = FakeClient(payload)
    out = select_highlights(transcript, count=3, model="claude-opus-5-5", client=client)
    assert len(out) == 1 and out[0].score == 9
    req = client.calls[0]
    assert req["model"] == "claude-opus-5-5"
    assert req["thinking"] == {"type": "adaptive"}
    assert req["output_config"]["format"]["type"] == "json_schema"
    assert "<transcript>" in req["messages"][0]["content"]


def test_select_highlights_refusal(transcript):
    with pytest.raises(RuntimeError, match="declined"):
        select_highlights(transcript, 3, "m", client=FakeClient({"highlights": []}, "refusal"))
