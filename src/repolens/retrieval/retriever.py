"""The retrieval pipeline: dense and BM25 search, fusion, reranking."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from repolens.config import RetrievalMode
from repolens.embedder import Embedder
from repolens.models import ScoredChunk
from repolens.retrieval.bm25 import encode_query
from repolens.retrieval.fusion import reciprocal_rank_fusion
from repolens.retrieval.reranker import Reranker
from repolens.store import ChunkStore


@dataclass(frozen=True)
class RetrievalResult:
    """`hits` is the answer. The other lists show what each stage returned, best first."""

    hits: list[ScoredChunk]
    dense: list[ScoredChunk] = field(default_factory=list)
    bm25: list[ScoredChunk] = field(default_factory=list)
    fused: list[ScoredChunk] = field(default_factory=list)
    reranked: list[ScoredChunk] = field(default_factory=list)


class Retriever:
    def __init__(
        self,
        store: ChunkStore,
        embedder: Embedder,
        reranker: Reranker | None = None,
        candidates: int = 30,
        rrf_k: int = 60,
    ):
        self._store = store
        self._embedder = embedder
        self._reranker = reranker
        self._candidates = candidates
        self._rrf_k = rrf_k
        self._pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="bm25")

    def search(
        self, query: str, mode: RetrievalMode = RetrievalMode.HYBRID_RERANK, top_k: int = 6
    ) -> RetrievalResult:
        if not query.strip():
            raise ValueError("The query is empty")
        if mode is RetrievalMode.DENSE:
            dense = self._search_dense(query)
            return RetrievalResult(hits=dense[:top_k], dense=dense)
        if mode is RetrievalMode.BM25:
            bm25 = self._search_bm25(query)
            return RetrievalResult(hits=bm25[:top_k], bm25=bm25)

        bm25_future = self._pool.submit(self._search_bm25, query)
        dense = self._search_dense(query)
        bm25 = bm25_future.result()
        fused = self._fuse(dense, bm25)
        if mode is RetrievalMode.HYBRID:
            return RetrievalResult(hits=fused[:top_k], dense=dense, bm25=bm25, fused=fused)

        reranked = self._rerank(query, fused)
        return RetrievalResult(reranked[:top_k], dense, bm25, fused, reranked)

    def _search_dense(self, query: str) -> list[ScoredChunk]:
        return self._store.search_dense(self._embedder.embed_query(query), self._candidates)

    def _search_bm25(self, query: str) -> list[ScoredChunk]:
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
