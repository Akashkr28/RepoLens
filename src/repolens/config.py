"""Settings from the environment, and corpus definitions from TOML files."""

import tomllib
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrievalMode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REPOLENS_", env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    data_dir: Path = Path("data")
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    max_chunk_tokens: int = Field(default=400, ge=100, le=512)
    max_file_bytes: int = Field(default=512_000, gt=0)

    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    retrieval_candidates: int = Field(default=30, ge=1, le=100)
    retrieval_top_k: int = Field(default=6, ge=1, le=30)
    rrf_k: int = Field(default=60, ge=1)
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_revision: str = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


class Corpus(BaseModel):
    """Which files of which repo to index. An empty include list means everything."""

    repo: str
    sha: str | None = None
    include: list[str] = []
    exclude: list[str] = []


def load_corpus(path: Path) -> Corpus:
    return Corpus.model_validate(tomllib.loads(path.read_text()))
