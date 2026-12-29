"""Settings from the environment, and corpus definitions from TOML files."""

import tomllib
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class RetrievalMode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


class Price(BaseModel):
    """USD per million tokens."""

    input: float
    output: float


# List prices on 2026-12-28 from platform.claude.com and aistudio.google.com. Gemini's free tier
# costs nothing, so for it these show what the same traffic would cost when paid.
DEFAULT_PRICES = {
    "claude-sonnet-5-6": Price(input=2.00, output=10.00),
    "claude-haiku-5-5": Price(input=0.10, output=0.50),
    "gemini-3.5-flash-lite": Price(input=0.30, output=2.50),
    "gemini-3.1-flash-lite": Price(input=0.25, output=1.50),
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="REPOLENS_", env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    # For searches. Ingestion waits longer.
    qdrant_timeout_seconds: int = Field(default=5, ge=1)
    data_dir: Path = Path("data")
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_revision: str = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    max_chunk_tokens: int = Field(default=400, ge=100, le=512)
    max_file_bytes: int = Field(default=512_000, gt=0)

    retrieval_mode: RetrievalMode = RetrievalMode.HYBRID_RERANK
    retrieval_candidates: int = Field(default=30, ge=1, le=100)
    # How many of the fused results the reranker reads. Its time grows in step with this.
    rerank_candidates: int = Field(default=30, ge=10, le=100)
    retrieval_top_k: int = Field(default=6, ge=1, le=30)
    rrf_k: int = Field(default=60, ge=1)
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_revision: str = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
    # Entries per cache. A retrieval result holds the text of up to 100 chunks.
    cache_size: int = Field(default=500, ge=1)

    # Claude is the default. Gemini is for development; don't mix the two in one eval.
    llm_provider: Literal["anthropic", "gemini"] = "anthropic"
    # Keys are named as in the providers' docs, without our prefix.
    anthropic_api_key: SecretStr | None = Field(default=None, validation_alias="ANTHROPIC_API_KEY")
    gemini_api_key: SecretStr | None = Field(default=None, validation_alias="GEMINI_API_KEY")
    repo: str = "fastapi/fastapi"
    # The longest silence allowed from the model, before or during an answer.
    llm_timeout_seconds: float = Field(default=60, gt=0)
    answer_model: str = "claude-sonnet-5-6"
    answer_effort: Literal["low", "medium", "high"] = "low"
    # Includes the model's thinking, which can't be turned off.
    answer_max_tokens: int = Field(default=8000, ge=1000)
    rewrite_model: str = "claude-haiku-5-5"
    gemini_answer_model: str = "gemini-3.5-flash-lite"
    gemini_rewrite_model: str = "gemini-3.5-flash-lite"

    # The eval judge is a stronger model than the one it grades, not the same one, because a model
    # tends to favour its own answers.
    judge_model: str = "claude-opus-5-6"
    gemini_judge_model: str = "gemini-3.8-flash"
    eval_requests_per_minute: float = Field(default=10, gt=0)

    # Limits per client address and minute: for questions and searches, and for cheap requests.
    heavy_requests_per_minute: int = Field(default=20, ge=1)
    light_requests_per_minute: int = Field(default=240, ge=1)
    # Questions and searches running at the same time, over all clients.
    max_running_requests: int = Field(default=8, ge=1)
    log_format: Literal["json", "text"] = "json"

    # For a public link: stops calling the LLM once the day's spending reaches the cap.
    demo_mode: bool = False
    daily_spend_cap_usd: float = Field(default=1.0, gt=0)

    model_prices: dict[str, Price] = DEFAULT_PRICES
    # Below this reranker score, the question is refused without calling the model.
    # Provisional: to be tuned on the Phase 4 development set with evals/tune_threshold.py.
    min_evidence_score: float = -3.0

    @property
    def active_api_key(self) -> str | None:
        gemini = self.llm_provider == "gemini"
        key = self.gemini_api_key if gemini else self.anthropic_api_key
        # An empty line in .env counts as no key.
        return key.get_secret_value().strip() or None if key else None

    @property
    def active_answer_model(self) -> str:
        return self.gemini_answer_model if self.llm_provider == "gemini" else self.answer_model

    @property
    def active_rewrite_model(self) -> str:
        return self.gemini_rewrite_model if self.llm_provider == "gemini" else self.rewrite_model

    @property
    def active_judge_model(self) -> str:
        return self.gemini_judge_model if self.llm_provider == "gemini" else self.judge_model


class Corpus(BaseModel):
    """Which files of which repo to index. An empty include list means everything."""

    repo: str
    sha: str | None = None
    include: list[str] = []
    exclude: list[str] = []


def load_corpus(path: Path) -> Corpus:
    return Corpus.model_validate(tomllib.loads(path.read_text()))
