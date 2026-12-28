import pytest

from repolens.retrieval.fusion import reciprocal_rank_fusion


def test_scores_match_the_formula():
    fused = dict(reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_agreement_beats_a_single_first_place():
    fused = reciprocal_rank_fusion([["a", "x", "b"], ["c", "y", "b"]])
    assert fused[0][0] == "b"


def test_small_k_favours_first_place():
    rankings = [["a", "x", "b"], ["c", "y", "b"]]
    assert reciprocal_rank_fusion(rankings, k=0)[0][0] != "b"


def test_one_list_keeps_its_order():
    assert [id_ for id_, _ in reciprocal_rank_fusion([["c", "a", "b"], []])] == ["c", "a", "b"]


def test_ties_are_broken_by_id():
    assert [i for i, _ in reciprocal_rank_fusion([["b"], ["a"]])] == ["a", "b"]


def test_nothing_to_fuse():
    assert reciprocal_rank_fusion([[], []]) == []
