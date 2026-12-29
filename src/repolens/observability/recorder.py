"""Sends each finished trace to SQLite and Prometheus."""

import logging

from repolens.observability.prometheus import PrometheusMetrics
from repolens.observability.store import TraceStore
from repolens.observability.trace import Trace

logger = logging.getLogger(__name__)


class TraceRecorder:
    def __init__(self, store: TraceStore, metrics: PrometheusMetrics):
        self.store = store
        self.metrics = metrics

    def __call__(self, trace: Trace) -> None:
        """Never raises: a full disk must not break an answer that has already been sent."""
        _log(trace)
        try:
            self.metrics.observe(trace)
            self.store.save(trace)
        except Exception:
            logger.exception("request %s: could not record the trace", trace.request_id)


def _log(trace: Trace) -> None:
    """One line per request. The question is left out, as in the stored trace."""
    logger.info(
        "request finished",
        extra={
            "request_id": trace.request_id,
            "status": trace.status,
            "mode": trace.mode,
            "model": trace.model,
            "timings_ms": trace.timings_ms,
            "input_tokens": trace.input_tokens,
            "output_tokens": trace.output_tokens,
            "cost_usd": trace.cost_usd,
            "cache_hit": trace.cache_hit,
            "degraded": trace.degraded,
            "dropped_citations": trace.dropped_citations,
        },
    )
