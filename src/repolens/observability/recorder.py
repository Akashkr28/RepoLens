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
        try:
            self.metrics.observe(trace)
            self.store.save(trace)
        except Exception:
            logger.exception("request %s: could not record the trace", trace.request_id)
