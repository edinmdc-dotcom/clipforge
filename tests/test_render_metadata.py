from clipforge.cli import build_parser
from clipforge.ingest import is_url, slugify
from clipforge.metadata import build_metadata, clean_hashtags
from clipforge.models import Highlight, Word
from clipforge.render import clip_words


def test_clip_words_relative_and_emphasis():
    words = [Word("Hello", 9.0, 9.5), Word("World!", 10.2, 10.8), Word("Money,", 11.0, 11.4), Word("x", 50, 51)]
    h = Highlight(10.0, 45.0, "h", "t", 8, "r", emphasis_words=["money", "WORLD"])
    out = clip_words(words, h)
    assert [w["text"] for w in out] == ["World!", "Money,"]
    assert out[0]["start"] == 0.2 and out[0]["emphasis"] and out[1]["emphasis"]


def test_clean_hashtags():
    assert clean_hashtags(["fun", "#Fun", "#two words", "#Šta"]) == ["#fun", "#twowords", "#Šta"]


def test_build_metadata_includes_credit():
    h = Highlight(1, 41, "hook", "Title", 9, "why", "Desc", ["#a"])
    m = build_metadata(h, 1, "video.mp4", "bs", "Jane Doe")
    assert m["title"] == "Title" and "Credit: Jane Doe" in m["description"]
    assert m["hashtags"] == ["#a"] and m["source"]["duration"] == 40


def test_ingest_helpers():
    assert is_url("https://youtu.be/x") and not is_url("/tmp/a.mp4")
    assert slugify("Moj video: Šta ima?") == "Moj_video_Šta_ima"


def test_cli_defaults():
    a = build_parser().parse_args(["in.mp4"])
    assert a.count == 10 and not a.dry_run and a.credit is None
