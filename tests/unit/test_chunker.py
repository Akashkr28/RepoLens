import pytest

from repolens.ingest.chunker import chunk_file
from repolens.ingest.tokens import SPECIAL_TOKENS
from repolens.models import SourceFile

LONG_FUNCTION = "def big():\n" + "\n".join(f"    value_{i} = call({i})" for i in range(200))
LONG_DOC = "# Guide\n" + "\n\n".join(f"Paragraph {i} has some words." for i in range(100))


def chunks_of(path, text, counter, max_tokens=100):
    return chunk_file(SourceFile(path, text), "o/r", "a" * 40, max_tokens, counter)


@pytest.mark.parametrize(
    ("path", "text"),
    [
        ("a.py", LONG_FUNCTION),
        ("a.md", LONG_DOC),
        ("a.js", LONG_FUNCTION),
        ("broken.py", "def f(:\n" + LONG_FUNCTION),
        ("one_line.js", "x+" * 1000),
        ("deep/" * 60 + "a.py", LONG_FUNCTION),
    ],
)
def test_no_chunk_exceeds_the_limit(path, text, counter):
    chunks = chunks_of(path, text, counter)
    assert len(chunks) > 1
    assert all(counter.count(c.embed_text) + SPECIAL_TOKENS <= 100 for c in chunks)


@pytest.mark.parametrize(("path", "text"), [("a.py", LONG_FUNCTION), ("a.md", LONG_DOC)])
def test_text_is_exactly_the_cited_lines(path, text, counter):
    lines = text.split("\n")
    for chunk in chunks_of(path, text, counter):
        assert chunk.text == "\n".join(lines[chunk.start_line - 1 : chunk.end_line])


def test_parts_of_a_long_function_keep_its_symbol(counter):
    chunks = chunks_of("a.py", LONG_FUNCTION, counter)
    assert {c.symbol for c in chunks} == {"big"}
    assert all("Symbol: big" in c.header for c in chunks)


def test_header_carries_the_heading_path(counter):
    (chunk,) = chunks_of("a.md", "# A\n\n## B\ntext", counter)
    assert chunk.heading_path == ["A", "B"]
    assert chunk.header == "File: a.md | Section: A > B"


def test_id_ignores_position_but_not_path(counter):
    (before,) = chunks_of("a.py", "def f(): ...", counter)
    (moved,) = chunks_of("a.py", "\n\n\ndef f(): ...", counter)
    (other,) = chunks_of("b.py", "def f(): ...", counter)
    assert before.id == moved.id and moved.start_line == 4
    assert before.id != other.id


def test_identical_chunks_in_one_file_get_different_ids(counter):
    first, second = chunks_of("a.py", "def f(): ...\ndef f(): ...", counter)
    assert first.content_hash == second.content_hash
    assert first.id != second.id
