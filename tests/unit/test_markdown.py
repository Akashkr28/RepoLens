import pytest

from repolens.ingest.markdown import find_sections


def sections(text):
    return [(s.first, s.last, s.heading_path) for s in find_sections(text.split("\n"))]


def test_heading_path_follows_nesting():
    text = "# A\nx\n## B\nx\n### C\nx\n## D\nx"
    assert sections(text) == [
        (1, 2, ("A",)),
        (3, 4, ("A", "B")),
        (5, 6, ("A", "B", "C")),
        (7, 8, ("A", "D")),
    ]


def test_text_before_first_heading_is_kept():
    assert sections("intro\n# A\nx") == [(1, 1, ()), (2, 3, ("A",))]


def test_heading_without_body_is_dropped_but_stays_in_the_path():
    assert sections("# A\n\n## B\nx") == [(3, 4, ("A", "B"))]


@pytest.mark.parametrize("fence", ["```", "~~~", "````"])
def test_comments_in_code_blocks_are_not_headings(fence):
    assert sections(f"# A\n{fence}python\n# not a heading\n{fence}\nx") == [(1, 5, ("A",))]


def test_shorter_fence_does_not_close_a_longer_one():
    assert sections("# A\n````\n```\n# no\n```\n# no\n````\n# B\nx") == [
        (1, 7, ("A",)),
        (8, 9, ("B",)),
    ]


def test_inline_triple_backticks_do_not_open_a_fence():
    assert sections("# A\n```x```\n# B\nx") == [(1, 2, ("A",)), (3, 4, ("B",))]


@pytest.mark.parametrize(
    ("heading", "title"),
    [
        ("# Install { #install }", "Install"),
        ("# Closed ##", "Closed"),
        ("# Learn C#", "Learn C#"),
        ("# Use `Depends`", "Use `Depends`"),
    ],
)
def test_title_cleanup(heading, title):
    assert sections(f"{heading}\nx")[0][2] == (title,)
