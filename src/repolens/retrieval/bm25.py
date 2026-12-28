"""BM25 as sparse vectors.

score(query, chunk) = sum over query terms of IDF(term) * weight(term, chunk)

We compute `weight`, which depends only on the chunk and the average chunk length. Qdrant
computes IDF at query time, so it stays correct as chunks come and go.
"""

import hashlib
from collections import Counter
from dataclasses import dataclass

from repolens.retrieval.tokenizer import tokenize

# Standard defaults. K1: how quickly repeats of a term stop adding to the score.
# B: how strongly long chunks are penalised.
K1 = 1.2
B = 0.75

# Increase when the tokenizer or the formula changes, so stored vectors get rewritten.
BM25_VERSION = 1


@dataclass(frozen=True)
class SparseVector:
    indices: list[int]
    values: list[float]


def average_length(texts: list[str]) -> float:
    return sum(len(tokenize(text)) for text in texts) / len(texts)


def encode_document(text: str, avg_len: float) -> SparseVector:
    terms = tokenize(text)
    length_penalty = 1 - B + B * len(terms) / avg_len
    return _to_vector(
        {
            term: count * (K1 + 1) / (count + K1 * length_penalty)
            for term, count in Counter(terms).items()
        }
    )


def encode_query(text: str) -> SparseVector:
    return _to_vector({term: 1.0 for term in tokenize(text)})


def _to_vector(weights: dict[str, float]) -> SparseVector:
    by_index: dict[int, float] = {}
    for term, weight in weights.items():
        index = _term_index(term)
        by_index[index] = by_index.get(index, 0.0) + weight
    return SparseVector(list(by_index), list(by_index.values()))


def _term_index(term: str) -> int:
    """Hash a term to Qdrant's 32-bit index, which avoids keeping a vocabulary in sync."""
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=4).digest())
