"""Create a retriever from settings, loading the local models."""

from qdrant_client import QdrantClient

from repolens.config import RetrievalMode, Settings
from repolens.embedder import BgeEmbedder
from repolens.retrieval.reranker import CrossEncoderReranker
from repolens.retrieval.retriever import Retriever
from repolens.store import ChunkStore, collection_name


def build_retriever(settings: Settings, repo: str, mode: RetrievalMode) -> Retriever:
    needs_reranker = mode is RetrievalMode.HYBRID_RERANK
    return Retriever(
        ChunkStore(QdrantClient(url=settings.qdrant_url, timeout=60), collection_name(repo)),
        BgeEmbedder(settings.embed_model, settings.embed_revision),
        CrossEncoderReranker(settings.rerank_model, settings.rerank_revision)
        if needs_reranker
        else None,
        settings.retrieval_candidates,
        settings.rrf_k,
    )
