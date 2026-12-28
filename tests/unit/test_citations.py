import pytest

from repolens.answer.citations import CitationFilter, permalink, strip_markers
from repolens.models import Chunk

KNOWN = {"c1", "c2", "c3"}


def run(pieces):
    filter_ = CitationFilter(KNOWN)
    text = "".join(filter_.feed(piece) for piece in pieces) + filter_.finish()
    return text, filter_.cited, filter_.invalid


@pytest.mark.parametrize(
    ("text", "shown", "cited", "invalid"),
    [
        ("Yes [c1].", "Yes [c1].", ["c1"], []),
        ("Yes [c9].", "Yes .", [], ["c9"]),
        ("A [c2][c1] B [c2]", "A [c2][c1] B [c2]", ["c2", "c1"], []),
        ("A [c1, c9, c3]", "A [c1][c3]", ["c1", "c3"], ["c9"]),
        ("x[0] and [link](url) [c", "x[0] and [link](url) [c", [], []),
        ("[c11]", "", [], ["c11"]),
        ("", "", [], []),
    ],
)
def test_filter_gives_the_same_result_however_text_is_split(text, shown, cited, invalid):
    expected = (shown, cited, invalid)
    assert run([text]) == expected
    assert run(list(text)) == expected
    for cut in range(len(text)):
        assert run([text[:cut], text[cut:]]) == expected


def test_unchecked_marker_is_never_emitted():
    filter_ = CitationFilter(KNOWN)
    assert filter_.feed("See [c") == "See "
    assert filter_.feed("9") == ""
    assert filter_.feed("] ok") == " ok"


def test_ordinary_text_is_not_delayed():
    assert CitationFilter(KNOWN).feed("plain text") == "plain text"


def test_strip_markers():
    assert strip_markers("A [c1] b[0] [c2, c3].") == "A  b[0] ."


@pytest.mark.parametrize(
    ("path", "ending"),
    [
        ("fastapi/routing.py", "fastapi/routing.py#L3-L9"),
        ("docs/index.md", "docs/index.md?plain=1#L3-L9"),
        ("a b/#x.py", "a%20b/%23x.py#L3-L9"),
    ],
)
def test_permalink(path, ending):
    chunk = Chunk(
        repo="o/r", commit_sha="a" * 40, path=path, start_line=3, end_line=9, symbol=None,
        heading_path=[], content_hash="h", header="", text="",
    )  # fmt: skip
    assert permalink(chunk) == f"https://github.com/o/r/blob/{'a' * 40}/{ending}"
