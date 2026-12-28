"""Fail CI when retrieval gets worse. Uses only the development split and no API key."""

import json
from pathlib import Path

BASELINE = Path("evals/baseline.json")
MAX_DROP = 0.03


def check(recall: float, dataset: str, corpus_sha: str, path: Path = BASELINE) -> str:
    """Return a message if Recall@5 is acceptable; raise ValueError if not."""
    baseline = json.loads(path.read_text())
    if (baseline["dataset_fingerprint"], baseline["corpus_sha"]) != (dataset, corpus_sha):
        raise ValueError(
            "The questions or the corpus changed since the baseline was saved, so the numbers "
            "can't be compared. Check the new score, then run `make baseline`."
        )
    before = baseline["recall@5"]
    summary = f"Recall@5 is {100 * recall:.1f}%, baseline {100 * before:.1f}%"
    # The small margin keeps a drop of exactly 3 points from failing through rounding.
    if before - recall > MAX_DROP + 1e-9:
        raise ValueError(f"{summary}. It may drop by at most {100 * MAX_DROP:.0f} points.")
    return summary


def save(recall: float, count: int, dataset: str, corpus_sha: str, path: Path = BASELINE) -> None:
    baseline = {
        "recall@5": recall,
        "answerable_questions": count,
        "split": "dev",
        "mode": "hybrid_rerank",
        "dataset_fingerprint": dataset,
        "corpus_sha": corpus_sha,
    }
    path.write_text(json.dumps(baseline, indent=2) + "\n")
