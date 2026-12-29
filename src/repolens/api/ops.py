"""Endpoints for operating the server."""

import asyncio
import logging
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST

from repolens.api.limits import light
from repolens.api.services import Services

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health")
async def health() -> dict[str, str]:
    """The process is alive. Checks nothing else, so an outage elsewhere can't cause restarts."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request, response: Response) -> dict[str, Any]:
    """Whether questions can be answered right now. 503 if not."""
    services: Services = request.app.state.services
    checks = {
        "index": await asyncio.to_thread(_index_exists, services),
        "llm_key": services.settings.active_api_key is not None,
    }
    if not all(checks.values()):
        response.status_code = 503
    return {"ready": all(checks.values()), "checks": checks}


def _index_exists(services: Services) -> bool:
    try:
        return services.retriever.index_exists()
    except Exception as error:
        logger.warning("The index can't be reached: %s", error)
        return False


@router.get("/metrics")
async def metrics(request: Request) -> Response:
    """Counters and histograms since the server started, in Prometheus format."""
    text = request.app.state.services.recorder.metrics.render()
    return Response(text, media_type=CONTENT_TYPE_LATEST)


@router.get("/stats", dependencies=[Depends(light)])
async def stats(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=10_000)] = 1000,
    cache_hit: bool | None = None,
) -> dict[str, Any]:
    """Latency percentiles per stage, cost and cache use over the latest requests."""
    return request.app.state.services.recorder.store.stats(limit, cache_hit)
