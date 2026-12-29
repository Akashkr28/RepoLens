"""The steps done by a person: verifying questions, and scoring answers to check the judge."""

import csv
import random
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from repolens.answer.citations import permalink
from repolens.evals.dataset import Question
from repolens.evals.metrics import cohens_kappa
from repolens.models import Chunk

SCORES = ("faithfulness", "correctness")


class Agreement(TypedDict):
    count: int
    exact_agreement: float
    kappa: float | None


def review_questions(
    questions: list[Question],
    files: dict[str, str],
    repo: str,
    sha: str,
    save: Callable[[list[Question]], None],
    ask: Callable[[str], str] = input,
) -> None:
    """Show each unreviewed question with its evidence, and save after every decision."""
    todo = [q for q in questions if q.status == "needs_review"]
    for number, question in enumerate(todo, start=1):
        print(f"\n{'=' * 80}\n{number} of {len(todo)}   {question.id}   {question.type}\n")
        print(f"QUESTION   {question.question}\nREFERENCE  {question.reference_answer}")
        for evidence in [r for e in question.expected for r in e.accepted]:
            chunk = Chunk(
                repo=repo, commit_sha=sha, path=evidence.path, start_line=evidence.start_line,
                end_line=evidence.end_line, symbol=None, heading_path=[], content_hash="",
                header="", text="",
            )  # fmt: skip
            print(f"\n--- {permalink(chunk)}")
            lines = files[evidence.path].split("\n")
            for line_number in range(evidence.start_line, evidence.end_line + 1):
                print(f"{line_number:5}  {lines[line_number - 1]}")
        if not question.expected:
            print("\nNo evidence: this should have no answer in the indexed files.")
        answer = ""
        while answer not in ("y", "n", "s", "q"):
            answer = ask("\nCorrect? [y]es, [n]o, [s]kip, [q]uit: ").strip().lower()
        if answer == "q":
            return
        if answer == "y":
            question.status = "verified"
        elif answer == "n":
            question.status = "rejected"
            question.note = ask("What is wrong? ").strip()
        save(questions)


def export_for_scoring(answers: list[dict], folder: Path, count: int = 15) -> list[str]:
    """Write a sample to score by hand. The judge's scores are left out, so they can't sway you."""
    judged = [a for a in answers if a["faithfulness"] is not None]
    sample = random.Random(0).sample(judged, min(count, len(judged)))
    folder.mkdir(parents=True, exist_ok=True)
    scores = folder / "scores.csv"
    if scores.exists() and any(any(row[s] for s in SCORES) for row in _read(scores)):
        raise ValueError(f"{scores} already has scores in it. Move it away first.")

    parts = ["# Answers to score", "", "Use evals/rubric.md. Write the scores in scores.csv."]
    for answer in sample:
        sources = "\n\n".join(
            f"**[{s['id']}] {s['chunk']['header']}**\n\n````\n{s['chunk']['text']}\n````"
            for s in answer["sources"]
        )
        parts.append(
            f"\n---\n\n## {answer['id']}: {answer['question']}\n\n"
            f"**Answer to score**\n\n{answer['answer']}\n\n"
            f"**Reference answer**\n\n{answer['reference_answer']}\n\n"
            f"<details><summary>Sources the model was given</summary>\n\n{sources}\n\n</details>"
        )
    (folder / "answers.md").write_text("\n".join(parts) + "\n")
    with scores.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["id", *SCORES])
        writer.writerows([a["id"], "", ""] for a in sample)
    return [a["id"] for a in sample]


def agreement(answers: list[dict], scores: Path) -> dict[str, Agreement]:
    """Compare the scores in the CSV with the judge's."""
    rows = [row for row in _read(scores) if all(row[s].strip() for s in SCORES)]
    if not rows:
        raise ValueError(f"No complete rows in {scores}")
    judged = {a["id"]: a for a in answers}
    result: dict[str, Agreement] = {}
    for name in SCORES:
        human = [int(row[name]) for row in rows]
        if not set(human) <= {0, 1, 2}:
            raise ValueError("Scores must be 0, 1 or 2")
        machine = [judged[row["id"]][name] for row in rows]
        same = sum(a == b for a, b in zip(human, machine, strict=True))
        result[name] = {
            "count": len(rows),
            "exact_agreement": same / len(rows),
            "kappa": cohens_kappa(human, machine),
        }
    return result


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))
