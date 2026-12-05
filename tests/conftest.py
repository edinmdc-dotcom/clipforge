import pytest

from clipforge.models import Segment, Transcript, Word


def make_transcript(n_sentences: int = 40, words_per: int = 12, word_s: float = 0.4) -> Transcript:
    """Synthetic transcript: sentences of `words_per` words, each `word_s` long."""
    segments, t = [], 0.0
    for s in range(n_sentences):
        words = []
        for i in range(words_per):
            text = f"w{s}_{i}" + ("." if i == words_per - 1 else "")
            words.append(Word(text, round(t, 3), round(t + word_s * 0.9, 3)))
            t += word_s
        segments.append(Segment(words[0].start, words[-1].end, " ".join(w.text for w in words), words))
        t += 0.3  # pause between sentences
    return Transcript("en", 0.99, round(t, 3), segments)


@pytest.fixture
def transcript():
    return make_transcript()
