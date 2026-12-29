"""In-memory caches for query embeddings and retrieval results."""

import time
from collections import OrderedDict
from collections.abc import Hashable
from dataclasses import replace
from threading import Lock
from typing import Any

from repolens.config import RetrievalMode
from repolens.embedder import Embedder
from repolens.observability.timing import elapsed_ms
from repolens.retrieval.retriever import RetrievalResult, Retriever
from repolens.store import ChunkStore


class LruCache:
    """Keeps the most recently used entries. Safe to use from several threads."""

    def __init__(self, size: int):
        self._size = size
        self._entries: OrderedDict[Hashable, Any] = OrderedDict()
        self._lock = Lock()

    def get(self, key: Hashable) -> Any | None:
        with self._lock:
            if key not in self._entries:
                return None
            self._entries.move_to_end(key)
            return self._entries[key]

    def put(self, key: Hashable, value: Any) -> None:
        with self._lock:
            self._entries[key] = value
            self._entries.move_to_end(key)
            if len(self._entries) > self._size:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


class CachedEmbedder:
    """A query's embedding depends only on the model, so it stays valid when the index changes."""

    def __init__(self, embedder: Embedder, size: int):
        self._embedder = embedder
        self.name = embedder.name
        self.dimension = embedder.dimension
        self.cache = LruCache(size)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embedder.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        key = (self.name, query)
        vector = self.cache.get(key)
        if vector is None:
            vector = self._embedder.embed_query(query)
            self.cache.put(key, vector)
        return vector


class CachedRetriever:
    """The key holds everything that can change the result, so nothing has to be invalidated."""

    def __init__(
        self, retriever: Retriever, embedder: CachedEmbedder, store: ChunkStore, size: int
    ):
        self._retriever = retriever
        self._embedder = embedder
        self._store = store
        self.cache = LruCache(size)

    def search(
        self, query: str, mode: RetrievalMode = RetrievalMode.HYBRID_RERANK, top_k: int = 6
    ) -> RetrievalResult:
        started = time.perf_counter()
        version = self._store.index_version()
        if version is None:
            # The index is being updated right now, so results may already be out of date.
            return self._retriever.search(query, mode, top_k)
        key = (query, mode, top_k, self._retriever.config_key, version)
        result = self.cache.get(key)
        if result is None:
            result = self._retriever.search(query, mode, top_k)
            # The reranker may work again next time.
            if not result.degraded:
                self.cache.put(key, result)
            return result
        return replace(result, cache_hit=True, timings_ms={"retrieval": elapsed_ms(started)})

    def index_exists(self) -> bool:
        return self._store.is_indexed()

    def index_version(self) -> str | None:
        return self._store.index_version()

    def clear(self) -> None:
        self.cache.clear()
        self._embedder.cache.clear()
