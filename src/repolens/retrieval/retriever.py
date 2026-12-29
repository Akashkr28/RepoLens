"""The retrieval pipeline: dense and BM25 search, fusion, reranking."""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Protocol

from repolens.config import RetrievalMode
from repolens.embedder import Embedder
from repolens.models import ScoredChunk
from repolens.observability.timing import timed
from repolens.retrieval.bm25 import encode_query
from repolens.retrieval.fusion import reciprocal_rank_fusion
from repolens.retrieval.reranker import Reranker
from repolens.store import ChunkStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievalResult:
    """`hits` is the answer. The other lists show what each stage returned, best first."""

    hits: list[ScoredChunk]
    dense: list[ScoredChunk] = field(default_factory=list)
    bm25: list[ScoredChunk] = field(default_factory=list)
    fused: list[ScoredChunk] = field(default_factory=list)
    reranked: list[ScoredChunk] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    cache_hit: bool = False
    # The reranker failed and `hits` are the fused results.
    degraded: bool = False


class Searcher(Protocol):
    def search(self, query: str, mode: RetrievalMode, top_k: int) -> RetrievalResult: ...


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 30,
        rerank_candidates: int = 30,
        rrf_k: int = 60,
        fall_back: bool = False,
    ):
        """With `fall_back`, a failing reranker is survived. Evals must not use it."""
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._candidates = candidates
        self._rrf_k = rrf_k
        self._fall_back = fall_back
        self._rerank_candidates = rerank_candidates
        self.config_key = (
            embedder.name, getattr(reranker, "name", None), candidates, rerank_candidates, rrf_k,
        )  # fmt: skip
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="bm25")

    def search(
        self, query: str, mode: RetrievalMode = RetrievalMode.HYBRID_RERANK, top_k: int = 6
    ) -> RetrievalResult:
        if not query.strip():
            raise ValueError("The query is empty")
        timings: dict[str, float] = {}
        with timed(timings, "retrieval"):
            result = self._run(query, mode, timings)
        ranked = result.reranked or result.fused or result.dense or result.bm25
        return replace(result, hits=ranked[:top_k])

    def _run(self, query: str, mode: RetrievalMode, timings: dict[str, float]) -> RetrievalResult:
        """Run the stages of the mode. `hits` is filled in by the caller."""
        if mode is RetrievalMode.DENSE:
            return RetrievalResult([], dense=self._search_dense(query, timings), timings_ms=timings)
        if mode is RetrievalMode.BM25:
            return RetrievalResult([], bm25=self._search_bm25(query, timings), timings_ms=timings)

        bm25_future = self._pool.submit(self._search_bm25, query, timings)
        dense = self._search_dense(query, timings)
        bm25 = bm25_future.result()
        with timed(timings, "fusion"):
            fused = self._fuse(dense, bm25)
        result = RetrievalResult([], dense, bm25, fused, timings_ms=timings)
        if mode is RetrievalMode.HYBRID:
            return result
        try:
            with timed(timings, "rerank"):
                reranked = self._rerank(query, fused[: self._rerank_candidates])
        except Exception:
            if not self._fall_back:
                raise
            logger.exception("Reranking failed, using the fused results")
            return replace(result, degraded=True)
        return replace(result, reranked=reranked)

    def _search_dense(self, query: str, timings: dict[str, float]) -> list[ScoredChunk]:
        with timed(timings, "embed"):
            vector = self._embedder.embed_query(query)
        with timed(timings, "dense"):
            return self._store.search_dense(vector, self._candidates)

    def _search_bm25(self, query: str, timings: dict[str, float]) -> list[ScoredChunk]:
        with timed(timings, "bm25"):
            return self._store.search_bm25(encode_query(query), self._candidates)

    def _fuse(self, dense: list[ScoredChunk], bm25: list[ScoredChunk]) -> list[ScoredChunk]:
        chunks = {hit.chunk.id: hit.chunk for hit in [*dense, *bm25]}
        rankings = [[hit.chunk.id for hit in dense], [hit.chunk.id for hit in bm25]]
        merged = reciprocal_rank_fusion(rankings, self._rrf_k)[: self._candidates]
        return [ScoredChunk(chunks[id_], score) for id_, score in merged]

    def _rerank(self, query: str, fused: list[ScoredChunk]) -> list[ScoredChunk]:
        if self._reranker is None:
            raise ValueError("hybrid_rerank needs a reranker")
        if not fused:
            return []
        scores = self._reranker.score(query, [hit.chunk.embed_text for hit in fused])
        rescored = [ScoredChunk(h.chunk, s) for h, s in zip(fused, scores, strict=True)]
        # sorted() is stable, so equal scores keep their fused order.
        return sorted(rescored, key=lambda hit: -hit.score)
