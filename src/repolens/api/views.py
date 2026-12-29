"""Read-only endpoints that exist for the web interface."""

import asyncio
import json
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field

from repolens.answer.answerer import MAX_QUESTION_CHARS
from repolens.answer.citations import permalink
from repolens.api.limits import heavy, light
from repolens.api.services import Services
from repolens.ingest.clone import GitError, run_git
from repolens.ingest.filters import decode_text
from repolens.models import ScoredChunk

EVAL_RESULTS = Path("evals/results")
CONTEXT_LINES = 15
MAX_SOURCE_LINES = 1000

router = APIRouter()


class InspectRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS, pattern=r"\S")


@router.get("/info")
async def info(request: Request) -> dict[str, Any]:
    """What is indexed, and which model answers."""
    services: Services = request.app.state.services
    return {
        "repo": services.settings.repo,
        "commit_sha": _commit_sha(services),
        "mode": services.settings.retrieval_mode.value,
        "answer_model": services.settings.active_answer_model,
        "demo": services.settings.demo_mode,
    }


@router.post("/inspect", dependencies=[Depends(heavy)])
async def inspect(body: InspectRequest, request: Request) -> dict[str, Any]:
    """The ranked results of every retrieval stage. Doesn't call the LLM."""
    services: Services = request.app.state.services
    settings = services.settings
    result = await asyncio.to_thread(
        services.retriever.search,
        body.question,
        settings.retrieval_mode,
        settings.retrieval_top_k,
    )
    stages = {name: getattr(result, name) for name in ("dense", "bm25", "fused", "reranked")}
    return {
        "mode": settings.retrieval_mode.value,
        "top_k": settings.retrieval_top_k,
        "cache_hit": result.cache_hit,
        "degraded": result.degraded,
        "timings_ms": result.timings_ms,
        "stages": {name: [_describe(hit) for hit in hits] for name, hits in stages.items()},
    }


@router.get("/source", dependencies=[Depends(light)])
async def source(
    request: Request,
    path: Annotated[str, Query(min_length=1, max_length=500)],
    start: Annotated[int, Query(ge=1)],
    end: Annotated[int, Query(ge=1)],
) -> dict[str, Any]:
    """Lines of a file at the indexed commit, with some context around them."""
    if not start <= end <= start + MAX_SOURCE_LINES:
        raise HTTPException(422, "Invalid line range")
    services: Services = request.app.state.services
    sha = _commit_sha(services)
    git_dir = services.settings.data_dir / "repos"
    git_dir /= f"{services.settings.repo.replace('/', '__')}.git"
    try:
        # Read from the commit, so a path like "../../etc/passwd" can't reach the file system.
        data = await asyncio.to_thread(
            run_git, "--git-dir", str(git_dir), "cat-file", "blob", f"{sha}:{path}"
        )
    except GitError:
        raise HTTPException(404, "No such file at the indexed commit") from None
    text, _ = decode_text(data)
    lines = text.split("\n") if text else []
    if end > len(lines):
        raise HTTPException(404, "No such lines in this file")
    first = max(1, start - CONTEXT_LINES)
    return {"first_line": first, "lines": lines[first - 1 : end + CONTEXT_LINES]}


@router.get("/evals/latest")
async def latest_evals() -> dict[str, Any] | None:
    """The newest saved eval report, without the scores of single questions."""
    reports = [json.loads(path.read_text()) for path in EVAL_RESULTS.glob("*.json")]
    if not reports:
        return None
    report = max(reports, key=lambda report: report["created_at"])
    for result in report["retrieval"].values():
        result.pop("per_question", None)
    return report


def _commit_sha(services: Services) -> str:
    """The index version starts with the commit SHA."""
    version = services.retriever.index_version()
    if version is None:
        raise HTTPException(503, "The index is being updated. Try again shortly.")
    return version.split(":")[0]


def _describe(hit: ScoredChunk) -> dict[str, Any]:
    chunk = hit.chunk
    return {
        "id": chunk.id,
        "score": hit.score,
        "path": chunk.path,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "symbol": chunk.symbol,
        "heading_path": chunk.heading_path,
        "url": permalink(chunk),
    }
