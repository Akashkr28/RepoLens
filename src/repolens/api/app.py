"""HTTP API. Run with `make serve`."""

import logging
from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from repolens.answer.answerer import MAX_QUESTION_CHARS, Answerer, Message
from repolens.answer.build import build_llm
from repolens.config import Settings
from repolens.retrieval.build import build_retriever


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS, pattern=r"\S")
    history: list[Message] = Field(default=[], max_length=50)


def build_answerer() -> Answerer:
    settings = Settings()
    return Answerer(
        build_retriever(settings, settings.repo, settings.retrieval_mode),
        build_llm(settings),
        settings,
    )


def create_app(make_answerer: Callable[[], Answerer] = build_answerer) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(level=logging.INFO)
        app.state.answerer = make_answerer()
        yield

    app = FastAPI(title="RepoLens", lifespan=lifespan)

    @app.post("/ask", response_class=EventSourceResponse)
    async def ask(body: AskRequest, request: Request) -> AsyncIterable[ServerSentEvent]:
        """Stream an answer as events: status, token, citations or refusal, metrics or error."""
        async for event in request.app.state.answerer.answer(body.question, body.history):
            yield ServerSentEvent(event=event.name, data=event.data)

    return app
