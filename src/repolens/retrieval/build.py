"""Create a retriever from settings, loading the local models."""

import logging

from repolens.config import RetrievalMode, Settings
from repolens.embedder import BgeEmbedder
from repolens.retrieval.cache import CachedEmbedder, CachedRetriever
from repolens.retrieval.reranker import CrossEncoderReranker, MissingReranker, Reranker
from repolens.retrieval.retriever import Retriever
from repolens.store import ChunkStore, collection_name, connect

logger = logging.getLogger(__name__)


def build_retriever(settings: Settings, repo: str, mode: RetrievalMode) -> Retriever:
    """Without caches, for the CLI and the evals. A failing reranker is an error."""
    return _build(settings, repo, mode, fall_back=False)[0]


def build_cached_retriever(settings: Settings, repo: str, mode: RetrievalMode) -> CachedRetriever:
    """For the server: with caches, and able to work without the reranker."""
    retriever, embedder, store = _build(settings, repo, mode, fall_back=True)
    return CachedRetriever(retriever, embedder, store, settings.cache_size)


def _build(
    settings: Settings, repo: str, mode: RetrievalMode, fall_back: bool
) -> tuple[Retriever, CachedEmbedder, ChunkStore]:
    client = connect(settings.qdrant_url, settings.qdrant_timeout_seconds)
    store = ChunkStore(client, collection_name(repo))
    embedder = CachedEmbedder(
        BgeEmbedder(settings.embed_model, settings.embed_revision), settings.cache_size
    )
    reranker = _load_reranker(settings, fall_back) if mode is RetrievalMode.HYBRID_RERANK else None
    retriever = Retriever(
        store, embedder, reranker, settings.retrieval_candidates, settings.rerank_candidates,
        settings.rrf_k, fall_back,
    )  # fmt: skip
    return retriever, embedder, store


def _load_reranker(settings: Settings, fall_back: bool) -> Reranker:
    try:
        return CrossEncoderReranker(settings.rerank_model, settings.rerank_revision)
    except Exception:
        if not fall_back:
            raise
        logger.exception("The reranker could not be loaded, continuing without it")
        return MissingReranker()
