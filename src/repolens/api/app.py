"""HTTP API. Run with `make serve`."""

import logging
from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request, Response
from fastapi.sse import EventSourceResponse, ServerSentEvent
from prometheus_client import CONTENT_TYPE_LATEST
from pydantic import BaseModel, Field

from repolens.answer.answerer import MAX_QUESTION_CHARS, Message
from repolens.api import views
from repolens.api.services import Services, build_services


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS, pattern=r"\S")
    history: list[Message] = Field(default=[], max_length=50)


def create_app(make_services: Callable[[], Services] = build_services) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO)
        app.state.services = make_services()
        yield

    app = FastAPI(title="RepoLens", lifespan=lifespan)
    app.include_router(views.router)

    @app.post("/ask", response_class=EventSourceResponse)
    async def ask(body: AskRequest, request: Request) -> AsyncIterable[ServerSentEvent]:
        """Stream an answer as events: status, token, citations or refusal, metrics or error."""
        async for event in request.app.state.services.answerer.answer(body.question, body.history):
            yield ServerSentEvent(event=event.name, data=event.data)

    @app.get("/metrics")
    async def metrics(request: Request) -> Response:
        """Counters and histograms since the server started, in Prometheus format."""
        text = request.app.state.services.recorder.metrics.render()
        return Response(text, media_type=CONTENT_TYPE_LATEST)

    @app.get("/stats")
    async def stats(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=10_000)] = 1000,
        cache_hit: bool | None = None,
    ) -> dict[str, Any]:
        """Latency percentiles per stage, cost and cache use over the latest requests."""
        return request.app.state.services.recorder.store.stats(limit, cache_hit)

    return app
