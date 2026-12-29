"""HTTP API. Run with `make serve`."""

from collections.abc import AsyncIterable, AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Request
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field

from repolens.answer.answerer import MAX_QUESTION_CHARS, Message
from repolens.api import ops, views
from repolens.api.limits import heavy
from repolens.api.services import Services, build_services
from repolens.config import Settings
from repolens.observability.logs import configure_logging

# Checked before the body is parsed. The longest valid request is about 170 KB.
MAX_BODY_BYTES = 256_000
WEB_APP = Path("frontend/dist")

router = APIRouter()


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS, pattern=r"\S")
    history: list[Message] = Field(default=[], max_length=20)


@router.post("/ask", response_class=EventSourceResponse, dependencies=[Depends(heavy)])
async def ask(body: AskRequest, request: Request) -> AsyncIterable[ServerSentEvent]:
    """Stream an answer as events: status, token, citations or refusal, metrics or error."""
    async for event in request.app.state.services.answerer.answer(body.question, body.history):
        yield ServerSentEvent(event=event.name, data=event.data)


def create_app(
    make_services: Callable[[], Services] = build_services, web_app: Path = WEB_APP
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.services = make_services()
        yield

    app = FastAPI(title="RepoLens", lifespan=lifespan, max_body_size=MAX_BODY_BYTES)
    for part in (router, views.router, ops.router):
        app.include_router(part)
        # The web app calls /api/..., so that its own files and the API can't clash.
        app.include_router(part, prefix="/api", include_in_schema=False)
    if web_app.is_dir():
        app.frontend("/", directory=web_app)
    return app


def production_app() -> FastAPI:
    configure_logging(as_json=Settings().log_format == "json")
    return create_app()
