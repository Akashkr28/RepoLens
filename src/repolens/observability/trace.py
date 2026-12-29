"""What we record about each request."""

import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from repolens.answer.llm import LLMEnd
from repolens.config import Price

logger = logging.getLogger(__name__)

# In the order they run. "retrieval" covers embed to rerank, with dense and BM25 in parallel.
# "first_token" and "total" are measured from the start of the request.
STAGES = (
    "rewrite", "embed", "dense", "bm25", "fusion", "rerank", "retrieval", "first_token",
    "generation", "total",
)  # fmt: skip


@dataclass
class Trace:
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())
    # Stays "cancelled" if the client disconnects before one of the others is set.
    status: Literal["answered", "refused", "error", "cancelled"] = "cancelled"
    mode: str = ""
    model: str | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    # None means unknown: the model has no configured price, or its reply was cut off.
    cost_usd: float | None = 0.0
    cache_hit: bool = False
    # The reranker failed, so the answer is based on the fused results.
    degraded: bool = False
    retrieved_ids: list[str] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)
    search_query: str = ""
    evidence_score: float | None = None
    stop_reason: str | None = None
    dropped_citations: list[str] = field(default_factory=list)

    def add_usage(self, model: str, end: LLMEnd, prices: dict[str, Price]) -> None:
        self.input_tokens += end.input_tokens
        self.output_tokens += end.output_tokens
        price = prices.get(model)
        if price is None:
            logger.warning("No price is configured for %s", model)
            self.cost_usd = None
        elif self.cost_usd is not None:
            cost = end.input_tokens * price.input + end.output_tokens * price.output
            self.cost_usd += cost / 1_000_000
