"""Run the pipeline on the golden questions and score the results."""

import asyncio
import hashlib
import json
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass

from repolens.answer.answerer import Answerer
from repolens.answer.llm import LLM, LLMEnd, LLMError, LLMRequest
from repolens.answer.prompt import ANSWER_SYSTEM
from repolens.config import RetrievalMode, Settings
from repolens.evals.dataset import Question
from repolens.evals.db import EvalDb
from repolens.evals.judge import SYSTEM as JUDGE_SYSTEM
from repolens.evals.judge import build_request, judge
from repolens.evals.metrics import citation_precision, mean, score_retrieval
from repolens.models import Chunk
from repolens.retrieval.retriever import RetrievalResult, Retriever

# Increase when the code in answer/ changes how a reply is read, so cached answers are redone.
ANSWER_LOGIC_VERSION = 2

RETRIEVAL_METRICS = ("recall@5", "recall@10", "mrr", "ndcg@10")


def evaluate_retrieval(
    retriever: Retriever, questions: list[Question], mode: RetrievalMode
) -> dict[str, dict[str, float]]:
    """Score every answerable question. Returns question ID -> metrics."""
    return {
        q.id: score_retrieval(
            [hit.chunk for hit in retriever.search(q.question, mode, top_k=10).hits], q.expected
        )
        for q in questions
        if q.answerable
    }


def average(scores: dict[str, dict[str, float]]) -> dict[str, float | None]:
    return {name: mean([s[name] for s in scores.values()]) for name in RETRIEVAL_METRICS}


class PacedLLM:
    """Spaces out requests to stay under a provider's requests-per-minute limit."""

    def __init__(self, llm: LLM, requests_per_minute: float):
        self._llm = llm
        self._interval = 60 / requests_per_minute
        self._next = 0.0

    async def stream(self, request: LLMRequest) -> AsyncGenerator[str | LLMEnd, None]:
        await asyncio.sleep(max(0.0, self._next - time.monotonic()))
        self._next = time.monotonic() + self._interval
        async for item in self._llm.stream(request):
            yield item


async def with_retries[T](
    work: Callable[[], Awaitable[T]], attempts: int = 4, wait: float = 20, limit: float = 240
) -> T:
    """Free tiers fail and stall at random, which shouldn't end a run of many questions."""
    for attempt in range(1, attempts + 1):
        try:
            return await asyncio.wait_for(work(), limit)
        except (LLMError, TimeoutError) as error:
            problem = error if isinstance(error, LLMError) else LLMError("No reply in time.")
            if attempt == attempts:
                raise problem from error
            print(f"    attempt {attempt} failed: {problem}", flush=True)
            await asyncio.sleep(wait * attempt)
    raise AssertionError("unreachable")


class RecordingRetriever:
    """Remembers the last result, because the judge needs the sources the model was given."""

    def __init__(self, retriever: Retriever):
        self._retriever = retriever
        self.last: RetrievalResult | None = None

    def search(self, query: str, mode: RetrievalMode, top_k: int) -> RetrievalResult:
        self.last = self._retriever.search(query, mode, top_k)
        return self.last


@dataclass
class AnswerEvaluator:
    retriever: Retriever
    llm: LLM
    settings: Settings
    db: EvalDb
    rubric: str

    async def evaluate(self, question: Question) -> dict:
        """Answer and judge one question. Raises LLMError if a model call fails."""
        record = await self._cached(self._answer_key(question), lambda: self._answer(question))
        record |= question.model_dump(include={"id", "question", "type", "reference_answer"})
        chunks = {c["id"]: Chunk.model_validate(c["chunk"]) for c in record["sources"]}

        record |= {"faithfulness": None, "correctness": None, "citation_precision": None}
        if question.answerable and record["refused"]:
            # Nothing to check for faithfulness, and refusing is simply the wrong answer.
            record |= {"correctness": 0, "reason": "Refused an answerable question."}
        elif question.answerable:
            cited = [chunks[id_] for id_ in record["cited"]]
            record["citation_precision"] = citation_precision(cited, question.expected)
            request = build_request(
                self.settings.active_judge_model,
                question.question,
                question.reference_answer,
                record["answer"],
                list(chunks.values()),
                self.rubric,
            )
            key = _key(
                "judge", request.model, request.effort, JUDGE_SYSTEM, self.rubric,
                question.question, question.reference_answer, record["answer"], record["sources"],
            )  # fmt: skip
            record |= await self._cached(key, lambda: self._judge(request))
        return record

    async def _cached(self, key: str, compute: Callable[[], Awaitable[dict]]) -> dict:
        value = self.db.get(key)
        if value is None:
            value = await compute()
            self.db.put(key, value)
        return dict(value)

    async def _answer(self, question: Question) -> dict:
        retriever = RecordingRetriever(self.retriever)
        answerer = Answerer(retriever, self.llm, self.settings)
        record: dict = {"answer": "", "refused": None, "cited": [], "sources": []}
        async for event in answerer.answer(question.question, []):
            if event.name == "token":
                record["answer"] += event.data["text"]
            elif event.name == "refusal":
                record["refused"] = event.data["reason"]
            elif event.name == "citations":
                record["cited"] = [c["id"] for c in event.data["citations"]]
            elif event.name == "metrics":
                record["metrics"] = event.data
            elif event.name == "error":
                raise LLMError(event.data["message"])
        hits = retriever.last.hits if retriever.last else []
        record["sources"] = [
            {"id": f"c{number}", "chunk": hit.chunk.model_dump()}
            for number, hit in enumerate(hits, 1)
        ]
        return record

    async def _judge(self, request: LLMRequest) -> dict:
        return (await judge(self.llm, request)).model_dump()

    def _answer_key(self, question: Question) -> str:
        """Everything that can change an answer, so that a cached one is never out of date."""
        s = self.settings
        found = self.retriever.search(question.question, s.retrieval_mode, s.retrieval_top_k)
        return _key(
            "answer", ANSWER_LOGIC_VERSION, question.question, s.active_answer_model,
            s.answer_effort, s.answer_max_tokens, s.min_evidence_score, ANSWER_SYSTEM,
            [hit.chunk.model_dump() for hit in found.hits],
            [hit.score for hit in found.reranked[:1]],
        )  # fmt: skip


def summarise_answers(records: list[dict]) -> dict[str, float | int | None]:
    answerable = [r for r in records if r["type"] != "unanswerable"]
    unanswerable = [r for r in records if r["type"] == "unanswerable"]
    judged = [r for r in answerable if r["faithfulness"] is not None]

    def share_of_two(name: str, rows: list[dict]) -> float | None:
        average_score = mean([r[name] for r in rows])
        return None if average_score is None else average_score / 2

    return {
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "judged": len(judged),
        "faithfulness": share_of_two("faithfulness", judged),
        "correctness": share_of_two("correctness", answerable),
        "citation_precision": mean([r["citation_precision"] for r in answerable]),
        "refusal_accuracy": mean([float(bool(r["refused"])) for r in unanswerable]),
        "wrong_refusals": mean([float(bool(r["refused"])) for r in answerable]),
        "dropped_citations": sum(len(r["metrics"]["dropped_citations"]) for r in records),
    }


def _key(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()
