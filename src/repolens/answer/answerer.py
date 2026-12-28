"""Answer a question: rewrite, retrieve, check the evidence, generate, verify citations."""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, Field

from repolens.answer.citations import CitationFilter, permalink, strip_markers
from repolens.answer.llm import LLM, LLMEnd, LLMError, LLMRequest, complete
from repolens.answer.prompt import (
    ANSWER_SYSTEM,
    REFUSAL,
    REWRITE_SYSTEM,
    build_question,
    source_ids,
)
from repolens.config import Settings
from repolens.models import Chunk
from repolens.retrieval.retriever import RetrievalResult, Retriever

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 6
CLOSEST_FILES = 3
MAX_QUESTION_CHARS = 2000


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)


@dataclass(frozen=True)
class Event:
    name: Literal["status", "token", "citations", "refusal", "metrics", "error"]
    data: dict[str, Any]


@dataclass
class Metrics:
    request_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    search_query: str = ""
    rewrite_ms: float | None = None
    retrieval_ms: float | None = None
    first_token_ms: float | None = None
    total_ms: float | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    evidence_score: float | None = None
    model: str | None = None
    stop_reason: str | None = None
    dropped_citations: list[str] = field(default_factory=list)

    def add_usage(self, end: LLMEnd) -> None:
        self.input_tokens += end.input_tokens
        self.output_tokens += end.output_tokens


class Answerer:
    def __init__(self, retriever: Retriever, llm: LLM, settings: Settings):
        self._retriever = retriever
        self._llm = llm
        self._settings = settings

    async def answer(self, question: str, history: list[Message]) -> AsyncIterator[Event]:
        """Yield events. Always ends with "metrics", or with "error" if something failed."""
        started = time.perf_counter()
        metrics = Metrics()
        try:
            async for event in self._run(question, history, metrics, started):
                yield event
        except LLMError as error:
            logger.warning("request %s: %s", metrics.request_id, error, exc_info=True)
            yield Event("error", {"message": str(error), "request_id": metrics.request_id})
            return
        except Exception:
            logger.exception("request %s failed", metrics.request_id)
            message = "Something went wrong while answering."
            yield Event("error", {"message": message, "request_id": metrics.request_id})
            return
        metrics.total_ms = _elapsed_ms(started)
        yield Event("metrics", vars(metrics))

    async def _run(
        self, question: str, history: list[Message], metrics: Metrics, started: float
    ) -> AsyncIterator[Event]:
        history = _recent(history)
        query = question
        if history:
            yield Event("status", {"stage": "rewriting"})
            rewrite_started = time.perf_counter()
            query = await self._rewrite(question, history, metrics)
            metrics.rewrite_ms = _elapsed_ms(rewrite_started)
        metrics.search_query = query

        yield Event("status", {"stage": "retrieving"})
        retrieval_started = time.perf_counter()
        # Embedding and reranking block, so they run on a thread to keep the server responsive.
        result = await asyncio.to_thread(
            self._retriever.search,
            query,
            self._settings.retrieval_mode,
            self._settings.retrieval_top_k,
        )
        metrics.retrieval_ms = _elapsed_ms(retrieval_started)
        metrics.evidence_score = evidence_score(result)

        if is_weak(result, self._settings.min_evidence_score):
            yield Event("token", {"text": REFUSAL})
            yield _refusal("weak_evidence", result)
            return

        yield Event("status", {"stage": "generating"})
        metrics.model = self._settings.active_answer_model
        sources = source_ids([hit.chunk for hit in result.hits])
        citations = CitationFilter(set(sources))
        answer = ""
        async for item in self._llm.stream(self._answer_request(query, history, sources)):
            if isinstance(item, LLMEnd):
                metrics.add_usage(item)
                metrics.stop_reason = item.stop_reason
                text = citations.finish()
            else:
                text = citations.feed(item)
            if text:
                metrics.first_token_ms = metrics.first_token_ms or _elapsed_ms(started)
                answer += text
                yield Event("token", {"text": text})

        if metrics.stop_reason == "refusal":
            raise LLMError("The model declined to answer this question.")
        if citations.invalid:
            metrics.dropped_citations = citations.invalid
            logger.warning(
                "request %s: dropped citations of unknown sources %s",
                metrics.request_id,
                citations.invalid,
            )
        if _says_not_found(answer):
            yield _refusal("not_in_sources", result)
            return
        yield Event(
            "citations",
            {"citations": [_describe(id_, sources[id_]) for id_ in citations.cited]},
        )

    async def _rewrite(self, question: str, history: list[Message], metrics: Metrics) -> str:
        """Make a follow-up question standalone. On failure, search with the original."""
        turns = "\n\n".join(f"{m.role}: {strip_markers(m.content)}" for m in history)
        request = LLMRequest(
            model=self._settings.active_rewrite_model,
            system=REWRITE_SYSTEM,
            messages=[
                {
                    "role": "user",
                    "content": f"<conversation>\n{turns}\n</conversation>\n\n"
                    f"Last question: {question}",
                }
            ],
            max_tokens=2000,
        )
        try:
            text, end = await complete(self._llm, request)
        except LLMError as error:
            logger.warning("request %s: rewrite failed: %s", metrics.request_id, error)
            return question
        metrics.add_usage(end)
        rewritten = text.strip()
        if end.stop_reason != "end_turn" or not 0 < len(rewritten) <= MAX_QUESTION_CHARS:
            logger.warning("request %s: rewrite was unusable", metrics.request_id)
            return question
        return rewritten

    def _answer_request(
        self, question: str, history: list[Message], sources: dict[str, Chunk]
    ) -> LLMRequest:
        # Old markers like [c1] pointed to other sources, so they are removed.
        turns = [{"role": m.role, "content": strip_markers(m.content)} for m in history]
        turns.append({"role": "user", "content": build_question(question, sources)})
        return LLMRequest(
            model=self._settings.active_answer_model,
            system=ANSWER_SYSTEM,
            messages=turns,
            max_tokens=self._settings.answer_max_tokens,
            effort=self._settings.answer_effort,
        )


def evidence_score(result: RetrievalResult) -> float | None:
    """The best reranker score. Other modes have no score that is comparable across queries."""
    return result.reranked[0].score if result.reranked else None


def is_weak(result: RetrievalResult, minimum: float) -> bool:
    if not result.hits:
        return True
    score = evidence_score(result)
    return score is not None and score < minimum


def _recent(history: list[Message]) -> list[Message]:
    """Keep the last few messages, starting with one from the user as the API requires."""
    recent = history[-HISTORY_MESSAGES:]
    while recent and recent[0].role != "user":
        recent = recent[1:]
    return recent


def _says_not_found(answer: str) -> bool:
    """The model is told to reply with this sentence alone, but sometimes explains itself first."""
    text = answer.strip().replace("\u2019", "'").rstrip(".")
    sentence = REFUSAL.rstrip(".")
    return text.startswith(sentence) or text.endswith(sentence)


def _refusal(reason: str, result: RetrievalResult) -> Event:
    closest: dict[str, dict[str, str]] = {}
    for hit in result.hits:
        path = hit.chunk.path
        closest.setdefault(path, {"path": path, "url": permalink(hit.chunk)})
    files = list(closest.values())[:CLOSEST_FILES]
    return Event("refusal", {"reason": reason, "closest_files": files})


def _describe(id_: str, chunk: Chunk) -> dict[str, Any]:
    return {
        "id": id_,
        "path": chunk.path,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "symbol": chunk.symbol,
        "heading_path": chunk.heading_path,
        "url": permalink(chunk),
        "text": chunk.text,
    }


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
