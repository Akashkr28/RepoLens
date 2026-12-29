"""Create a retriever from settings, loading the local models."""

from repolens.config import RetrievalMode, Settings
from repolens.embedder import BgeEmbedder
from repolens.retrieval.cache import CachedEmbedder, CachedRetriever
from repolens.retrieval.reranker import CrossEncoderReranker
from repolens.retrieval.retriever import Retriever
from repolens.store import ChunkStore, collection_name, connect


def build_retriever(settings: Settings, repo: str, mode: RetrievalMode) -> Retriever:
    """Without caches, for the CLI and the evals."""
    return _build(settings, repo, mode)[0]


def build_cached_retriever(settings: Settings, repo: str, mode: RetrievalMode) -> CachedRetriever:
    """With caches, for the server."""
    retriever, embedder, store = _build(settings, repo, mode)
    return CachedRetriever(retriever, embedder, store, settings.cache_size)


def _build(settings: Settings, repo: str, mode: RetrievalMode):
    store = ChunkStore(connect(settings.qdrant_url), collection_name(repo))
    embedder = CachedEmbedder(
        BgeEmbedder(settings.embed_model, settings.embed_revision), settings.cache_size
    )
    reranker = None
    if mode is RetrievalMode.HYBRID_RERANK:
        reranker = CrossEncoderReranker(settings.rerank_model, settings.rerank_revision)
    retriever = Retriever(
        store,
        embedder,
        reranker,
        settings.retrieval_candidates,
        settings.rerank_candidates,
        settings.rrf_k,
    )
    return retriever, embedder, store
