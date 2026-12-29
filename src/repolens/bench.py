"""Latency benchmark: python -m repolens.bench [--llm]

Runs the real pipeline in this process, so HTTP overhead is not included. Without --llm the model
is replaced by one that answers at once, which measures everything up to generation for free.
"""

import argparse
import asyncio
import json
import sys
import time
from collections.abc import AsyncGenerator, Callable
from datetime import UTC, datetime
from pathlib import Path

import psutil

from repolens.answer.answerer import Answerer
from repolens.answer.build import build_llm
from repolens.answer.llm import LLM, LLMEnd, LLMRequest
from repolens.config import Settings
from repolens.evals.report import describe_environment
from repolens.observability.timing import summarise
from repolens.observability.trace import STAGES, Trace
from repolens.retrieval.build import build_cached_retriever
from repolens.retrieval.cache import CachedRetriever

QUESTION_FILES = (
    Path("evals/datasets/golden.jsonl"),
    Path("evals/datasets/threshold_probe.jsonl"),
)
RESULTS = Path("benchmarks/results")
TARGETS_MS = {"retrieval": 500, "first_token": 2500}
RETRIEVAL_STAGES = ("embed", "dense", "bm25", "fusion", "rerank")

# For the estimate only. Development runs used about 1,800 input and 150 output tokens per answer.
# Rounded up because other models count tokens differently and bill for thinking.
ASSUMED_INPUT_TOKENS = 2500
ASSUMED_OUTPUT_TOKENS = 600


# Share of the CPU already in use above which other programs distort the results.
BUSY = 0.2


def cpu_in_use(seconds: float = 5) -> float:
    """Share of all CPU time used by any program, measured now.

    Not the load average: it covers the past minutes, so it still counts a benchmark that has just
    finished, and it counts waiting threads as well as running ones.
    """
    return psutil.cpu_percent(interval=seconds) / 100


class InstantLLM:
    async def stream(self, request: LLMRequest) -> AsyncGenerator[str | LLMEnd, None]:
        yield "ok"
        yield LLMEnd("end_turn", 0, 0)


def load_benchmark_questions(count: int) -> list[str]:
    lines = [line for path in QUESTION_FILES for line in path.read_text().splitlines()]
    questions = list(dict.fromkeys(json.loads(line)["question"] for line in lines))
    if count > len(questions):
        raise ValueError(f"Only {len(questions)} different questions are available")
    return questions[:count]


def estimate_cost(calls: int, settings: Settings) -> float:
    price = settings.model_prices.get(settings.active_answer_model)
    if price is None:
        raise ValueError(f"No price is configured for {settings.active_answer_model}")
    per_call = ASSUMED_INPUT_TOKENS * price.input + ASSUMED_OUTPUT_TOKENS * price.output
    return calls * per_call / 1_000_000


def confirm(calls: int, settings: Settings, ask: Callable[[str], str] = input) -> bool:
    cost = estimate_cost(calls, settings)
    print(
        f"This makes up to {calls} calls to {settings.active_answer_model}. Estimated cost: "
        f"${cost:.2f} at list price, assuming {ASSUMED_INPUT_TOKENS} input and "
        f"{ASSUMED_OUTPUT_TOKENS} output tokens per call."
    )
    try:
        return ask("Continue? [y/N]: ").strip().lower() == "y"
    except EOFError:
        return False


async def run_round(
    answerer: Answerer, traces: list[Trace], questions: list[str], concurrency: int
) -> dict:
    """Ask every question once, with `concurrency` requests in progress at any time."""
    traces.clear()
    waiting = iter(questions)

    async def worker() -> None:
        for question in waiting:
            async for _ in answerer.answer(question, []):
                pass

    started = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    seconds = time.perf_counter() - started

    finished = [t for t in traces if t.status in ("answered", "refused")]
    by_stage = {s: [t.timings_ms[s] for t in finished if s in t.timings_ms] for s in STAGES}
    return {
        "concurrency": concurrency,
        "requests": len(traces),
        "failed": len(traces) - len(finished),
        "cache_hits": sum(t.cache_hit for t in traces),
        "requests_per_second": round(len(traces) / seconds, 2),
        "cost_usd": sum(t.cost_usd or 0 for t in traces),
        "stages_ms": {stage: summarise(values) for stage, values in by_stage.items() if values},
    }


async def benchmark(
    retriever: CachedRetriever,
    llm: LLM,
    settings: Settings,
    questions: list[str],
    levels: list[int],
) -> list[dict]:
    traces: list[Trace] = []
    answerer = Answerer(retriever, llm, settings, traces.append)
    # The first request after loading a model is slower, and isn't what "cold cache" means here.
    async for _ in answerer.answer("warm-up question about routing", []):
        pass

    rounds = []
    for concurrency in levels:
        retriever.clear()
        for cache in ("cold", "warm"):
            result = await run_round(answerer, traces, questions, concurrency)
            rounds.append({"cache": cache} | result)
            print(f"  concurrency {concurrency}, {cache} cache: done", flush=True)
    return rounds


def check_targets(rounds: list[dict], measured_llm: bool) -> list[str]:
    """Compare the cold-cache p95 with each target, and name the slowest stage on a miss."""
    lines = []
    for result in (r for r in rounds if r["cache"] == "cold"):
        stages = result["stages_ms"]
        for stage, target in TARGETS_MS.items():
            if stage not in stages or (stage == "first_token" and not measured_llm):
                continue
            p95 = stages[stage]["p95"]
            verdict = "met" if p95 < target else "MISSED"
            text = f"{stage} p95 at concurrency {result['concurrency']}: {p95:.0f} ms, "
            text += f"target {target} ms: {verdict}"
            if p95 >= target:
                parts = ["retrieval", "generation"]
                if stage == "retrieval":
                    parts = list(RETRIEVAL_STAGES)
                slowest = max((s for s in parts if s in stages), key=lambda s: stages[s]["p95"])
                text += f". Slowest part: {slowest}, p95 {stages[slowest]['p95']:.0f} ms"
            lines.append(text)
    return lines


def to_markdown(report: dict) -> str:
    stages = [s for s in STAGES if any(s in r["stages_ms"] for r in report["rounds"])]
    if not report["llm"]:
        stages = [s for s in stages if s not in ("first_token", "generation", "total")]
    environment = report["environment"]
    lines = [
        "# Latency benchmark",
        "",
        *(
            [
                f"> **Don't quote these numbers.** Other programs were using "
                f"{report['cpu_in_use_before']:.0%} of the CPU when this started.",
                "",
            ]
            if report["cpu_in_use_before"] > BUSY
            else []
        ),
        f"{report['requests']} different questions per round. "
        + (f"Answers by `{report['llm']}`." if report["llm"] else "Retrieval only, no LLM calls."),
        "",
        "p50 / p95 / p99 in milliseconds:",
        "",
        "| Concurrency | Cache | " + " | ".join(stages) + " | Requests/s | Failed |",
        "|---|---|" + "---|" * (len(stages) + 2),
    ]
    for r in report["rounds"]:
        cells = [
            " / ".join(f"{r['stages_ms'][s][p]:.0f}" for p in ("p50", "p95", "p99"))
            if s in r["stages_ms"]
            else "-"
            for s in stages
        ]
        lines.append(
            f"| {r['concurrency']} | {r['cache']} | {' | '.join(cells)} "
            f"| {r['requests_per_second']} | {r['failed']} |"
        )
    lines += ["", "## Targets", ""] + [f"- {line}" for line in report["targets"]]
    lines += [
        "",
        "## Setup",
        "",
        f"- Date: {report['created_at']}",
        f"- Retrieval mode: {report['mode']}, reranking {report['rerank_candidates']} chunks",
        f"- CPU in use before the start: {report['cpu_in_use_before']:.0%}",
        f"- Index: `{report['index_version']}`",
        f"- Code: `{environment['code_commit']}`",
        f"- Hardware: {environment['hardware']}",
        "- Dense and BM25 search run in parallel, so stages don't add up to the retrieval time.",
        "- Measured inside one process, without HTTP.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m repolens.bench")
    parser.add_argument("--requests", type=int, default=100)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 5, 10])
    parser.add_argument("--llm", action="store_true", help="call the real model; asks first")
    args = parser.parse_args()

    settings = Settings()
    try:
        questions = load_benchmark_questions(args.requests)
        calls = 2 * len(args.concurrency) * len(questions)
        if args.llm and not confirm(calls, settings):
            sys.exit("Not started.")
    except ValueError as error:
        sys.exit(f"error: {error}")

    load = cpu_in_use()
    if load > BUSY:
        print(f"Warning: the machine is busy ({load:.0%} of its CPU in use). Close other apps.")
    retriever = build_cached_retriever(settings, settings.repo, settings.retrieval_mode)
    llm = build_llm(settings) if args.llm else InstantLLM()
    rounds = asyncio.run(benchmark(retriever, llm, settings, questions, args.concurrency))
    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    report = {
        "created_at": created_at,
        "requests": len(questions),
        "llm": settings.active_answer_model if args.llm else None,
        "mode": settings.retrieval_mode.value,
        "rerank_candidates": settings.rerank_candidates,
        "cpu_in_use_before": load,
        "index_version": retriever.index_version(),
        "environment": describe_environment(),
        "rounds": rounds,
        "targets": check_targets(rounds, measured_llm=args.llm),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = created_at.replace(":", "").replace("-", "")[:15]
    path = RESULTS / f"{stamp}-{'full' if args.llm else 'retrieval'}.md"
    path.write_text(to_markdown(report))
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"\n{path.read_text()}\nSaved as {path}")


if __name__ == "__main__":
    main()
