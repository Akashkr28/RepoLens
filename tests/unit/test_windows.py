import pytest

from repolens.ingest.windows import chunk_windows, split_range


def test_every_line_is_covered_and_budget_holds(counter):
    lines = [f"word{i} a b c" for i in range(100)]
    pieces = split_range(lines, 1, 100, 25, counter)
    covered = [n for p in pieces for n in range(p.start_line, p.end_line + 1)]
    assert covered == list(range(1, 101))
    assert all(counter.count(p.text) <= 25 for p in pieces)


def test_windows_overlap(counter):
    text = "\n".join(f"line {i}" for i in range(200))
    pieces = chunk_windows(text, 100, counter)
    for before, after in zip(pieces, pieces[1:], strict=False):
        assert before.start_line < after.start_line <= before.end_line < after.end_line


def test_prefers_to_cut_at_a_blank_line(counter):
    lines = ["a b", "a b", "a b", "", "c d", "c d", "c d"]
    first, second = split_range(lines, 1, 7, 10, counter)
    assert (first.start_line, first.end_line) == (1, 3)
    assert second.start_line == 5


def test_prefers_to_cut_where_indentation_is_lowest(counter):
    lines = [
        "def f():",
        "    if a:",
        "        b c d",
        "    if e:",
        "        g h i",
        "        j k l",
    ]
    first, second = split_range(lines, 1, 6, 15, counter)
    assert first.end_line == 3
    assert second.text.startswith("    if e:")


def test_one_huge_line_is_split_but_keeps_its_line_number(counter):
    lines = ["short", "x " * 50, "end"]
    pieces = split_range(lines, 1, 3, 20, counter)
    huge = [p for p in pieces if p.start_line == 2]
    assert len(huge) == 3
    assert "".join(p.text for p in huge) == lines[1]
    assert all(p.end_line == 2 and counter.count(p.text) <= 20 for p in huge)


@pytest.mark.parametrize("long_line", [59, 60, 61, 200])
def test_overlap_before_a_long_line_never_repeats_a_window(counter, long_line):
    text = "\n".join(["a b c"] * 30 + ["x " * long_line] + ["a b c"] * 30)
    pieces = chunk_windows(text, 60, counter)
    ends = [p.end_line for p in pieces]
    assert ends == sorted(ends)
    assert len({(p.start_line, p.end_line, p.text) for p in pieces if len(p.text) > 200}) <= 4
    multi_line = [p.end_line for p in pieces if p.end_line > p.start_line]
    assert len(multi_line) == len(set(multi_line))


def test_blank_input_gives_no_pieces(counter):
    assert chunk_windows("\n\n  \n", 50, counter) == []
