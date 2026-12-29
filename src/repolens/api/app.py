"""HTTP API. Run with `make serve`."""

import logging
from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from repolens.answer.answerer import MAX_QUESTION_CHARS, Answerer, Message
from repolens.answer.build import build_llm
from repolens.config import Settings
from repolens.observability.prometheus import PrometheusMetrics
from repolens.observability.recorder import TraceRecorder
from repolens.observability.store import TraceStore
from repolens.retrieval.build import build_cached_retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS, pattern=r"\S")
    history: list[Message] = Field(default=[], max_length=50)


def build_answerer(recorder: TraceRecorder) -> Answerer:
    settings = Settings()
    return Answerer(
        build_cached_retriever(settings, settings.repo, settings.retrieval_mode),
        build_llm(settings),
        settings,
        recorder,
    )


def build_recorder() -> TraceRecorder:
    return TraceRecorder(TraceStore(Settings().data_dir / "repolens.db"), PrometheusMetrics())


def create_app(
    make_answerer: Callable[[TraceRecorder], Answerer] = build_answerer,
    make_recorder: Callable[[], TraceRecorder] = build_recorder,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO)
        app.state.recorder = make_recorder()
        app.state.answerer = make_answerer(app.state.recorder)
        yield

    app = FastAPI(title="RepoLens", lifespan=lifespan)

    @app.post("/ask", response_class=EventSourceResponse)
    async def ask(body: AskRequest, request: Request) -> AsyncIterable[ServerSentEvent]:
        """Stream an answer as events: status, token, citations or refusal, metrics or error."""
        async for event in request.app.state.answerer.answer(body.question, body.history):
            yield ServerSentEvent(event=event.name, data=event.data)

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        """Counters and histograms since the server started, in Prometheus format."""
        return Response(request.app.state.recorder.metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/stats")
    async def stats(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=10_000)] = 1000,
        cache_hit: bool | None = None,
    ) -> dict[str, Any]:
        """Latency percentiles per stage, cost and cache use over the latest requests."""
        return request.app.state.recorder.store.stats(limit, cache_hit)

    return app
