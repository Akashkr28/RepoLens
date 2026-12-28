"""Show how each evidence threshold would split answerable from unanswerable questions.

    uv run python evals/tune_threshold.py evals/datasets/golden.jsonl

Questions in the test split are left out, so the threshold is never tuned on them.
"""

import json
import sys
from pathlib import Path

from repolens.answer.answerer import evidence_score
from repolens.config import RetrievalMode, Settings
from repolens.retrieval.build import build_retriever


def main(path: Path) -> None:
    settings = Settings()
    mode = RetrievalMode.HYBRID_RERANK
    retriever = build_retriever(settings, settings.repo, mode)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [row for row in rows if row.get("split") != "test"]
    for row in rows:
        row.setdefault("answerable", row.get("type") != "unanswerable")
    for row in rows:
        score = evidence_score(retriever.search(row["question"], mode))
        row["score"] = float("-inf") if score is None else score

    for row in sorted(rows, key=lambda row: row["score"]):
        print(
            f"{row['score']:8.2f}  {'answerable  ' if row['answerable'] else 'UNANSWERABLE'}",
            end="",
        )
        print(f"  {row['question']}")

    answerable = [row["score"] for row in rows if row["answerable"]]
    unanswerable = [row["score"] for row in rows if not row["answerable"]]
    print("\nthreshold  answerable refused  unanswerable refused")
    for threshold in range(-10, 9):
        wrongly = sum(score < threshold for score in answerable)
        rightly = sum(score < threshold for score in unanswerable)
        print(
            f"{threshold:9}  {wrongly:>9} of {len(answerable):<6}"
            f"  {rightly:>10} of {len(unanswerable)}"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
