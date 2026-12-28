"""Retrieval and citation metrics, computed from line ranges."""

import math
from collections import Counter

from repolens.evals.dataset import Evidence, LineRange
from repolens.models import Chunk

# How much of the shorter of the two ranges must overlap for a chunk to count as a match.
MIN_OVERLAP = 0.5


def matches(chunk: Chunk, evidence: Evidence) -> bool:
    return any(_overlaps(chunk, lines) for lines in evidence.accepted)


def _overlaps(chunk: Chunk, lines: LineRange) -> bool:
    if chunk.path != lines.path:
        return False
    first = max(chunk.start_line, lines.start_line)
    last = min(chunk.end_line, lines.end_line)
    shorter = min(chunk.end_line - chunk.start_line, lines.end_line - lines.start_line) + 1
    return (last - first + 1) / shorter >= MIN_OVERLAP


def recall_at(ranked: list[Chunk], expected: list[Evidence], k: int) -> float:
    """Share of the expected line ranges found by at least one of the first k chunks."""
    found = sum(any(matches(chunk, e) for chunk in ranked[:k]) for e in expected)
    return found / len(expected)


def reciprocal_rank(ranked: list[Chunk], expected: list[Evidence]) -> float:
    for rank, chunk in enumerate(ranked, start=1):
        if any(matches(chunk, e) for e in expected):
            return 1 / rank
    return 0.0


def ndcg_at(ranked: list[Chunk], expected: list[Evidence], k: int) -> float:
    """A chunk scores only if it finds a range that no earlier chunk found.

    Without that rule, a long function split into three chunks would count three times.
    """
    remaining = list(expected)
    gained = 0.0
    for rank, chunk in enumerate(ranked[:k], start=1):
        found = [e for e in remaining if matches(chunk, e)]
        if found:
            gained += 1 / math.log2(rank + 1)
            remaining = [e for e in remaining if e not in found]
    ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(len(expected), k) + 1))
    return gained / ideal


def score_retrieval(ranked: list[Chunk], expected: list[Evidence]) -> dict[str, float]:
    return {
        "recall@5": recall_at(ranked, expected, 5),
        "recall@10": recall_at(ranked, expected, 10),
        "mrr": reciprocal_rank(ranked, expected),
        "ndcg@10": ndcg_at(ranked, expected, 10),
    }


def citation_precision(cited: list[Chunk], expected: list[Evidence]) -> float | None:
    """Share of cited chunks that match an expected range. None if nothing was cited.

    This is a lower bound: a cited chunk can support the answer without being the one we expected.
    """
    if not cited:
        return None
    return sum(any(matches(chunk, e) for e in expected) for chunk in cited) / len(cited)


def mean(values: list[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return sum(known) / len(known) if known else None


def cohens_kappa(first: list[int], second: list[int]) -> float | None:
    """Agreement beyond chance. None when both raters gave one identical score throughout."""
    total = len(first)
    observed = sum(a == b for a, b in zip(first, second, strict=True)) / total
    counts_a, counts_b = Counter(first), Counter(second)
    by_chance = sum(counts_a[score] * counts_b[score] for score in counts_a) / total**2
    return None if by_chance == 1 else (observed - by_chance) / (1 - by_chance)
