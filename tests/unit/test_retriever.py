import threading

import pytest

from repolens.config import RetrievalMode
from repolens.ingest.chunker import chunk_file
from repolens.models import ScoredChunk, SourceFile
from repolens.retrieval.retriever import Retriever


class FakeStore:
    """Returns fixed results and records which searches ran."""

    def __init__(self, dense, bm25):
        self.results = {"dense": dense, "bm25": bm25}
        self.calls = []

    def _search(self, name, limit):
        self.calls.append(name)
        return self.results[name][:limit]

    def search_dense(self, vector, limit):
        return self._search("dense", limit)

    def search_bm25(self, vector, limit):
        return self._search("bm25", limit)


class FakeReranker:
    """Scores a chunk by the number in its text, so the wanted order is known."""

    def score(self, query, texts):
        self.texts = texts
        return [float(text.split()[-1]) for text in texts]


@pytest.fixture
def chunks(counter):
    return [
        chunk_file(SourceFile(f"f{i}.txt", f"number {i}"), "o/r", "a" * 40, 100, counter)[0]
        for i in range(40)
    ]


@pytest.fixture
def parts(chunks, embedder):
    hits = [ScoredChunk(c, 1.0 - i / 100) for i, c in enumerate(chunks)]
    store = FakeStore(dense=hits[:30], bm25=hits[10:40])
    reranker = FakeReranker()
    return store, reranker, Retriever(store, embedder, reranker)


def paths(hits):
    return [hit.chunk.path for hit in hits]


@pytest.mark.parametrize(
    ("mode", "searches"),
    [("dense", {"dense"}), ("bm25", {"bm25"}), ("hybrid", {"dense", "bm25"})],
)
def test_each_mode_runs_only_what_it_needs(parts, mode, searches):
    store, reranker, retriever = parts
    result = retriever.search("q", RetrievalMode(mode))
    assert set(store.calls) == searches
    assert not hasattr(reranker, "texts")
    assert len(result.hits) == 6 and result.reranked == []


def test_hybrid_puts_chunks_found_by_both_first(parts):
    result = parts[2].search("q", RetrievalMode.HYBRID)
    dense, bm25 = set(paths(result.dense)), set(paths(result.bm25))
    assert set(paths(result.hits)) <= dense & bm25
    assert len(result.fused) == 30


def test_reranker_sees_fused_candidates_and_sets_the_final_order(parts):
    _, reranker, retriever = parts
    result = retriever.search("q", RetrievalMode.HYBRID_RERANK)
    assert len(reranker.texts) == 30
    assert reranker.texts[0].startswith("File: ")
    scores = [hit.score for hit in result.reranked]
    assert scores == sorted(scores, reverse=True)
    assert set(paths(result.reranked)) == set(paths(result.fused))
    assert result.hits == result.reranked[:6]


def test_top_k_can_be_raised_for_evals(parts):
    assert len(parts[2].search("q", top_k=10).hits) == 10


def test_searches_overlap_in_time(parts, embedder, monkeypatch):
    store, _, retriever = parts
    both_running = threading.Barrier(2, timeout=5)

    def meet(name):
        both_running.wait()  # raises unless the other search is running too
        return store.results[name]

    monkeypatch.setattr(store, "search_dense", lambda *_: meet("dense"))
    monkeypatch.setattr(store, "search_bm25", lambda *_: meet("bm25"))
    assert retriever.search("q", RetrievalMode.HYBRID).hits


def test_no_results(embedder):
    retriever = Retriever(FakeStore([], []), embedder, FakeReranker())
    assert retriever.search("q").hits == []


def test_blank_query_is_rejected(parts):
    with pytest.raises(ValueError, match="empty"):
        parts[2].search("  ")


def test_rerank_mode_without_a_reranker(parts, embedder):
    with pytest.raises(ValueError, match="needs a reranker"):
        Retriever(parts[0], embedder).search("q")


def test_rerank_candidates_limits_the_expensive_step(parts, embedder):
    store, reranker, _ = parts
    result = Retriever(store, embedder, reranker, rerank_candidates=10).search("q", top_k=10)
    assert len(reranker.texts) == 10
    assert set(paths(result.hits)) == set(paths(result.fused[:10]))


class BrokenReranker:
    def score(self, query, texts):
        raise RuntimeError("out of memory")


def test_broken_reranker_falls_back_to_fused_results(parts, embedder, caplog):
    store = parts[0]
    result = Retriever(store, embedder, BrokenReranker(), fall_back=True).search("q")
    assert result.degraded and result.reranked == []
    assert result.hits == result.fused[:6]
    assert "out of memory" in caplog.text


def test_broken_reranker_is_an_error_for_the_evals(parts, embedder):
    with pytest.raises(RuntimeError):
        Retriever(parts[0], embedder, BrokenReranker()).search("q")
