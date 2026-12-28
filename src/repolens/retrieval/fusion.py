"""Reciprocal Rank Fusion (Cormack, Clarke and Büttcher, 2009)."""


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge ranked ID lists: each list adds 1 / (k + rank) to an ID's score, rank from 1.

    Only ranks are used, because cosine similarities and BM25 scores are on different scales.
    A larger k narrows the gap between top ranks, so agreement between lists counts for more.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking, start=1):
            scores[id_] = scores.get(id_, 0.0) + 1 / (k + rank)
    # The ID breaks ties, so results are the same on every run.
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))
