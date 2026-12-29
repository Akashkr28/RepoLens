import pytest

from repolens.answer.llm import LLMEnd
from repolens.config import Price
from repolens.observability.prometheus import PrometheusMetrics
from repolens.observability.recorder import TraceRecorder
from repolens.observability.store import TraceStore
from repolens.observability.timing import percentile, summarise, timed
from repolens.observability.trace import Trace

PRICES = {"big": Price(input=2, output=10), "small": Price(input=0.1, output=0.5)}


def test_nearest_rank_percentiles():
    values = [float(n) for n in range(100, 0, -1)]
    assert [percentile(values, p) for p in (50, 95, 99, 100)] == [50, 95, 99, 100]
    assert percentile([7.0], 95) == 7
    assert percentile([1.0, 2.0], 50) == 1
    assert summarise([1.0, 2.0, 3.0]) == {"count": 3, "p50": 2, "p95": 3, "p99": 3}


def test_timed_records_even_when_the_block_fails():
    timings = {}
    with pytest.raises(ZeroDivisionError), timed(timings, "stage"):
        1 / 0  # noqa: B018
    assert timings["stage"] >= 0


def test_cost_adds_up_over_models():
    trace = Trace()
    trace.add_usage("small", LLMEnd("end_turn", 1_000_000, 0), PRICES)
    trace.add_usage("big", LLMEnd("end_turn", 0, 100_000), PRICES)
    assert trace.cost_usd == pytest.approx(0.1 + 1.0)


def test_unknown_price_gives_no_cost_rather_than_a_wrong_one():
    trace = Trace()
    trace.add_usage("new-model", LLMEnd("end_turn", 100, 100), PRICES)
    trace.add_usage("big", LLMEnd("end_turn", 100, 100), PRICES)
    assert trace.cost_usd is None
    assert trace.input_tokens == 200


def make(status="answered", retrieval=100.0, cost=0.01, hit=False, tokens=10):
    return Trace(
        status=status, timings_ms={"retrieval": retrieval, "total": retrieval * 2},
        cost_usd=cost, cache_hit=hit, output_tokens=tokens,
    )  # fmt: skip


def test_stats():
    store = TraceStore(":memory:")
    for n in range(1, 101):
        store.save(make(retrieval=float(n), hit=n <= 25))
    store.save(make("refused", retrieval=1000.0, cost=0.0, tokens=0))
    store.save(make("error", retrieval=1000.0, cost=None))

    stats = store.stats()
    assert stats["requests"] == 102
    assert stats["statuses"] == {"answered": 100, "refused": 1, "error": 1}
    assert stats["stages_ms"]["retrieval"]["p50"] == 51
    assert stats["cost_usd"]["mean_per_model_call_request"] == pytest.approx(0.01)
    assert stats["cost_usd"]["requests_with_unknown_cost"] == 1
    assert store.stats(cache_hit=True)["stages_ms"]["retrieval"]["p99"] == 25
    assert store.stats(limit=2)["requests"] == 2


def test_stats_without_any_requests():
    assert TraceStore(":memory:").stats()["requests"] == 0


def test_traces_survive_a_restart_and_hold_no_question(tmp_path):
    path = tmp_path / "x" / "db"
    trace = make()
    trace.search_query = "my secret question"
    TraceStore(path).save(trace)
    assert TraceStore(path).stats()["requests"] == 1
    assert b"secret" not in b"".join(f.read_bytes() for f in path.parent.iterdir())


def test_failing_to_record_never_breaks_a_request(caplog):
    class BrokenStore:
        def save(self, trace):
            raise OSError("disk full")

    TraceRecorder(BrokenStore(), PrometheusMetrics())(make())
    assert "disk full" in caplog.text


def test_prometheus_counts_cache_results_only_when_retrieval_ran():
    metrics = PrometheusMetrics()
    metrics.observe(make(hit=True))
    metrics.observe(Trace(status="error"))
    text = metrics.render().decode()
    assert 'repolens_retrieval_cache_total{result="hit"} 1.0' in text
    assert 'result="miss"' not in text
