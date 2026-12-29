import asyncio

import pytest

from repolens import bench
from repolens.config import Settings
from repolens.ingest.chunker import chunk_file
from repolens.models import ScoredChunk, SourceFile
from repolens.retrieval.retriever import RetrievalResult

SETTINGS = Settings(_env_file=None)


def test_there_are_enough_different_questions():
    questions = bench.load_benchmark_questions(100)
    assert len(set(questions)) == 100
    with pytest.raises(ValueError, match="different questions"):
        bench.load_benchmark_questions(10_000)


def test_cost_estimate():
    # 2,500 input at $2 and 600 output at $10 per million is $0.011 a call.
    assert bench.estimate_cost(600, SETTINGS) == pytest.approx(6.6)


@pytest.mark.parametrize(("reply", "allowed"), [("y", True), ("", False), ("no", False)])
def test_only_a_clear_yes_starts_paid_calls(reply, allowed, capsys):
    assert bench.confirm(600, SETTINGS, lambda _: reply) is allowed
    assert "$6.60" in capsys.readouterr().out


def test_no_terminal_means_no():
    def closed(_):
        raise EOFError

    assert bench.confirm(1, SETTINGS, closed) is False


def test_rounds_keep_the_requested_concurrency(counter):
    chunk = chunk_file(SourceFile("a.txt", "x"), "o/r", "a" * 40, 100, counter)[0]
    seen = set()

    class FakeRetriever:
        cleared = 0

        def clear(self):
            seen.clear()
            self.cleared += 1

        def search(self, query, mode, top_k):
            hit = query in seen
            seen.add(query)
            hits = [ScoredChunk(chunk, 5.0)]
            return RetrievalResult(hits, reranked=hits, timings_ms={"retrieval": 1}, cache_hit=hit)

    active = peak = 0

    class SlowLLM(bench.InstantLLM):
        async def stream(self, request):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.005)
            active -= 1
            async for item in super().stream(request):
                yield item

    retriever = FakeRetriever()
    questions = [f"q{n}" for n in range(12)]
    rounds = asyncio.run(bench.benchmark(retriever, SlowLLM(), SETTINGS, questions, [1, 4]))
    assert [(r["concurrency"], r["cache"], r["requests"], r["cache_hits"]) for r in rounds] == [
        (1, "cold", 12, 0), (1, "warm", 12, 12), (4, "cold", 12, 0), (4, "warm", 12, 12),
    ]  # fmt: skip
    assert peak == 4 and retriever.cleared == 2


def test_missed_target_names_the_bottleneck():
    stages = {
        "embed": {"p95": 20}, "rerank": {"p95": 600}, "retrieval": {"p95": 630},
        "first_token": {"p95": 700},
    }  # fmt: skip
    rounds = [{"cache": "cold", "concurrency": 1, "stages_ms": stages}]
    (line,) = bench.check_targets(rounds, measured_llm=False)
    assert "630 ms" in line and "MISSED" in line and "rerank, p95 600" in line
    assert len(bench.check_targets(rounds, measured_llm=True)) == 2


@pytest.mark.parametrize(("load", "warned"), [(0.05, False), (0.9, True)])
def test_report_warns_when_the_machine_was_busy(load, warned):
    report = {
        "requests": 1, "llm": None, "rounds": [], "targets": [], "created_at": "now",
        "index_version": "v", "mode": "hybrid", "rerank_candidates": 30, "cpu_in_use_before": load,
        "environment": {"code_commit": "c", "hardware": "h"},
    }  # fmt: skip
    assert ("Don't quote" in bench.to_markdown(report)) is warned
