import math

import pytest

from repolens.evals.dataset import Evidence, LineRange
from repolens.evals.metrics import (
    citation_precision,
    cohens_kappa,
    matches,
    mean,
    ndcg_at,
    recall_at,
    reciprocal_rank,
)
from repolens.models import Chunk


def chunk(path, start, end):
    return Chunk(
        repo="o/r", commit_sha="a" * 40, path=path, start_line=start, end_line=end, symbol=None,
        heading_path=[], content_hash="h", header="", text="",
    )  # fmt: skip


def lines(path, start, end, *alternatives):
    return Evidence(path=path, start_line=start, end_line=end, alternatives=list(alternatives))


NOISE = chunk("x.py", 1, 5)


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        (10, 19, True),
        (1, 100, True),  # contains the evidence
        (12, 13, True),  # part of a function that was split
        (15, 40, True),  # half of the evidence
        (16, 40, False),
        (20, 30, False),
        (1, 9, False),
    ],
)
def test_overlap_rule(start, end, expected):
    assert matches(chunk("a.py", start, end), lines("a.py", 10, 19)) is expected


def test_same_lines_in_another_file_do_not_match():
    assert not matches(chunk("b.py", 10, 19), lines("a.py", 10, 19))


def test_an_alternative_counts():
    evidence = lines("a.py", 1, 5, LineRange(path="b.py", start_line=1, end_line=5))
    assert matches(chunk("b.py", 1, 5), evidence)
    assert recall_at([chunk("b.py", 1, 5)], [evidence], 5) == 1


def test_recall_counts_each_expected_range():
    expected = [lines("a.py", 1, 5), lines("b.py", 1, 5)]
    ranked = [chunk("a.py", 1, 5), NOISE, NOISE, NOISE, NOISE, chunk("b.py", 1, 5)]
    assert recall_at(ranked, expected, 5) == 0.5
    assert recall_at(ranked, expected, 10) == 1


def test_reciprocal_rank():
    assert reciprocal_rank([NOISE, NOISE, chunk("a.py", 1, 5)], [lines("a.py", 1, 5)]) == 1 / 3
    assert reciprocal_rank([NOISE], [lines("a.py", 1, 5)]) == 0


def test_ndcg():
    expected = [lines("a.py", 1, 5), lines("b.py", 1, 5)]
    a, b = chunk("a.py", 1, 5), chunk("b.py", 1, 5)
    assert ndcg_at([a, b], expected, 10) == pytest.approx(1)
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at([NOISE, a], expected, 10) == pytest.approx((1 / math.log2(3)) / ideal)


def test_ndcg_does_not_reward_pieces_of_the_same_evidence_twice():
    expected = [lines("a.py", 1, 30), lines("b.py", 1, 5)]
    pieces = [chunk("a.py", 1, 10), chunk("a.py", 11, 20), chunk("a.py", 21, 30)]
    assert ndcg_at(pieces, expected, 10) == ndcg_at(pieces[:1], expected, 10)


def test_citation_precision():
    expected = [lines("a.py", 1, 5)]
    assert citation_precision([chunk("a.py", 1, 5), NOISE], expected) == 0.5
    assert citation_precision([], expected) is None


def test_mean_skips_missing_values():
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None


def test_kappa():
    assert cohens_kappa([0, 1, 2], [0, 1, 2]) == 1
    # Worked example: 7 of 10 agree, 0.5 expected by chance.
    human, judge = [1] * 5 + [0] * 5, [1, 1, 1, 1, 0, 0, 0, 0, 1, 1]
    assert cohens_kappa(human, judge) == pytest.approx((0.7 - 0.5) / 0.5)
    assert cohens_kappa([2, 2], [2, 2]) is None
