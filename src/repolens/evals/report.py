"""Write eval results as JSON and Markdown."""

import json
import platform
import subprocess
from pathlib import Path

from repolens.evals.dataset import Question
from repolens.evals.metrics import mean

RESULTS = Path("evals/results")


def describe_environment() -> dict[str, str]:
    commit = _output("git", "rev-parse", "HEAD") or "unknown"
    if _output("git", "status", "--porcelain", "--", "src", "evals/rubric.md", "evals/datasets"):
        commit += " (with uncommitted changes)"
    cpu = _output("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor()
    memory = _output("sysctl", "-n", "hw.memsize")
    if memory:
        cpu += f", {int(memory) // 2**30} GB RAM"
    return {"code_commit": commit, "hardware": cpu, "system": platform.platform()}


def recall_by_type(
    scores: dict[str, dict[str, float]], questions: list[Question]
) -> dict[str, float | None]:
    types = {q.id: q.type for q in questions}
    return {
        type_: mean([s["recall@5"] for id_, s in scores.items() if types[id_] == type_])
        for type_ in ("docs", "code", "multi_file")
    }


def to_markdown(report: dict) -> str:
    count = report["questions"]
    lines = [f"# Eval results: {report['split']} split", ""]
    if report["unreviewed"]:
        lines += [
            f"> **Draft.** {report['unreviewed']} of {count['total']} questions haven't been "
            "reviewed by a person. Don't quote these numbers.",
            "",
        ]
    lines += [
        f"{count['total']} questions, {count['answerable']} answerable. "
        f"One answerable question is {100 / count['answerable']:.1f} points.",
        "",
        "## Retrieval",
        "",
        "| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 | Recall@5: docs | code | multi-file |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for mode, result in report["retrieval"].items():
        s, by_type = result["average"], result["recall@5_by_type"]
        lines.append(
            f"| {mode} | {_pct(s['recall@5'])} | {_pct(s['recall@10'])} | {s['mrr']:.3f} "
            f"| {s['ndcg@10']:.3f} | {_pct(by_type['docs'])} | {_pct(by_type['code'])} "
            f"| {_pct(by_type['multi_file'])} |"
        )
    if report["answers"]:
        lines += [
            "",
            "## Answers",
            "",
            "| Mode | Faithfulness | Correctness | Citation precision | Refusal accuracy "
            "| Wrong refusals |",
            "|---|---|---|---|---|---|",
        ]
        for mode, s in report["answers"].items():
            lines.append(
                f"| {mode} | {_pct(s['faithfulness'])} | {_pct(s['correctness'])} "
                f"| {_pct(s['citation_precision'])} | {_pct(s['refusal_accuracy'])} "
                f"| {_pct(s['wrong_refusals'])} |"
            )
        lines += [
            "",
            f"Answers by `{report['models']['answer']}`, judged by `{report['models']['judge']}`. "
            "Faithfulness and correctness are average scores out of 2, as a percentage. Citation "
            "precision is a lower bound: other sources can support an answer too.",
        ]
    environment = report["environment"]
    lines += [
        "",
        "## Setup",
        "",
        f"- Date: {report['created_at']}",
        f"- Corpus: {report['corpus']['repo']} at `{report['corpus']['sha']}`",
        f"- Code: `{environment['code_commit']}`",
        f"- Hardware: {environment['hardware']}",
        f"- Dataset fingerprint: `{report['dataset_fingerprint']}`",
        f"- Settings: {', '.join(f'{k}={v}' for k, v in report['settings'].items())}",
        "",
    ]
    return "\n".join(lines)


def save(report: dict) -> Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    stamp = report["created_at"].replace(":", "").replace("-", "")[:15]
    draft = "-draft" if report["unreviewed"] else ""
    path = RESULTS / f"{stamp}-{report['split']}{draft}.md"
    path.write_text(to_markdown(report))
    path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    return path


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _output(*command: str) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout.strip()
    except OSError:
        return ""
