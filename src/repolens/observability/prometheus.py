"""Counters and histograms for GET /metrics."""

from prometheus_client import CollectorRegistry, Counter, Histogram, generate_latest

from repolens.observability.trace import Trace

# Seconds. Close together around the targets of 0.5 s for retrieval and 2.5 s for the first token.
BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.4, 0.5, 0.75, 1, 1.5, 2, 2.5, 3.5, 5, 10, 30, 60)


class PrometheusMetrics:
    def __init__(self) -> None:
        # Our own registry, so that several apps can exist in one process, as in tests.
        self._registry = CollectorRegistry()
        self._requests = Counter(
            "repolens_requests", "Requests by outcome", ["status"], registry=self._registry
        )
        self._stages = Histogram(
            "repolens_stage_seconds",
            "Time spent in each stage",
            ["stage"],
            buckets=BUCKETS,
            registry=self._registry,
        )
        self._tokens = Counter(
            "repolens_tokens", "LLM tokens", ["direction"], registry=self._registry
        )
        self._cost = Counter("repolens_cost_usd", "LLM cost in USD", registry=self._registry)
        self._cache = Counter(
            "repolens_retrieval_cache", "Retrieval cache lookups", ["result"],
            registry=self._registry,
        )  # fmt: skip

        self._degraded = Counter(
            "repolens_degraded_requests", "Requests answered without the reranker",
            registry=self._registry,
        )  # fmt: skip

    def observe(self, trace: Trace) -> None:
        self._degraded.inc(trace.degraded)
        self._requests.labels(trace.status).inc()
        for stage, milliseconds in trace.timings_ms.items():
            self._stages.labels(stage).observe(milliseconds / 1000)
        self._tokens.labels("input").inc(trace.input_tokens)
        self._tokens.labels("output").inc(trace.output_tokens)
        self._cost.inc(trace.cost_usd or 0)
        if "retrieval" in trace.timings_ms:
            self._cache.labels("hit" if trace.cache_hit else "miss").inc()

    def render(self) -> bytes:
        return generate_latest(self._registry)
