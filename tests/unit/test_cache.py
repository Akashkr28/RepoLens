from concurrent.futures import ThreadPoolExecutor

import pytest

from repolens.config import RetrievalMode
from repolens.ingest.chunker import chunk_file
from repolens.ingest.sync import sync_chunks
from repolens.models import SourceFile
from repolens.retrieval.cache import CachedEmbedder, CachedRetriever, LruCache
from repolens.retrieval.retriever import Retriever

HYBRID = RetrievalMode.HYBRID


def test_lru_drops_the_least_recently_used():
    cache = LruCache(2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")
    cache.put("c", 3)
    assert (cache.get("a"), cache.get("b"), cache.get("c")) == (1, None, 3)


def test_lru_from_many_threads():
    cache = LruCache(50)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda n: (cache.put(n % 80, n), cache.get(n % 80)), range(5000)))
    assert len(cache._entries) == 50


@pytest.fixture
def index(store, embedder, counter):
    store.prepare(embedder.name, embedder.dimension)

    def fill(text, sha="a" * 40):
        sync_chunks(chunk_file(SourceFile("a.md", text), "o/r", sha, 100, counter), store, embedder)
        embedder.embedded.clear()

    fill("# A\nfirst text")
    return fill


@pytest.fixture
def cached(index, store, embedder):
    wrapped = CachedEmbedder(embedder, 10)
    return CachedRetriever(Retriever(store, wrapped), wrapped, store, 10)


def test_second_search_is_a_hit_with_the_same_result(cached, embedder):
    first, second = cached.search("text", HYBRID), cached.search("text", HYBRID)
    assert (first.cache_hit, second.cache_hit) == (False, True)
    assert first.hits == second.hits
    assert set(first.timings_ms) == {"embed", "dense", "bm25", "fusion", "retrieval"}
    assert set(second.timings_ms) == {"retrieval"}
    assert embedder.embedded == ["text"]


def test_other_mode_or_top_k_is_a_miss_but_reuses_the_embedding(cached, embedder):
    cached.search("text", HYBRID)
    assert not cached.search("text", RetrievalMode.DENSE).cache_hit
    assert not cached.search("text", HYBRID, top_k=1).cache_hit
    assert embedder.embedded == ["text"]


def test_new_commit_or_changed_content_is_never_served_from_the_cache(cached, index):
    cached.search("text", HYBRID)
    index("# A\nfirst text", sha="b" * 40)
    moved = cached.search("text", HYBRID)
    assert not moved.cache_hit
    assert moved.hits[0].chunk.commit_sha == "b" * 40
    index("# A\nother text", sha="b" * 40)
    changed = cached.search("text", HYBRID)
    assert not changed.cache_hit
    assert "other" in changed.hits[0].chunk.text


def test_nothing_is_cached_while_the_index_is_changing(cached, store):
    store.save_metadata({"index_version": ""})
    cached.search("text", HYBRID)
    assert not cached.search("text", HYBRID).cache_hit


def test_reindexing_the_same_content_keeps_the_version(index, store):
    before = store.index_version()
    index("# A\nfirst text")
    assert before.startswith("a" * 40) and store.index_version() == before


def test_results_without_the_reranker_are_not_cached(index, store, embedder):
    class FlakyReranker:
        broken = True

        def score(self, query, texts):
            if self.broken:
                raise RuntimeError("busy")
            return [1.0] * len(texts)

    reranker, wrapped = FlakyReranker(), CachedEmbedder(embedder, 10)
    cached = CachedRetriever(
        Retriever(store, wrapped, reranker, fall_back=True), wrapped, store, 10
    )
    assert cached.search("text").degraded
    reranker.broken = False
    recovered = cached.search("text")
    assert not recovered.degraded and not recovered.cache_hit
