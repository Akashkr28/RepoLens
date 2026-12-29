"""Eval commands: python -m repolens.evals {check,run,gate,review,export,agreement}"""

import argparse
import asyncio
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from repolens.answer.build import build_llm
from repolens.answer.llm import LLMError
from repolens.config import Corpus, RetrievalMode, Settings, load_corpus
from repolens.evals import gate, human, report
from repolens.evals.dataset import (
    Question,
    find_problems,
    fingerprint,
    load_questions,
    save_questions,
)
from repolens.evals.db import EvalDb
from repolens.evals.judge import RUBRIC
from repolens.evals.runner import (
    AnswerEvaluator,
    PacedLLM,
    average,
    evaluate_retrieval,
    summarise_answers,
    with_retries,
)
from repolens.ingest.clone import fetch_commit, parse_github_url
from repolens.ingest.pipeline import load_files
from repolens.retrieval.build import build_retriever
from repolens.retrieval.retriever import Retriever

CORPUS = Path("corpora/fastapi.toml")
SCORING = Path("evals/human")
MAIN_MODE = RetrievalMode.HYBRID_RERANK


def pinned_sha(corpus: Corpus) -> str:
    if corpus.sha is None:
        raise ValueError("Evals need a corpus with a pinned commit, or scores can't be compared")
    return corpus.sha


def indexed_files(corpus: Corpus, settings: Settings) -> dict[str, str]:
    name = parse_github_url(corpus.repo).replace("/", "__")
    git_dir = settings.data_dir / "repos" / f"{name}.git"
    git_dir.parent.mkdir(parents=True, exist_ok=True)
    fetch_commit(corpus.repo, pinned_sha(corpus), git_dir)
    loaded = load_files(git_dir, pinned_sha(corpus), corpus, settings.max_file_bytes)
    return {file.path: file.text for file in loaded.files}


def checked_questions(corpus: Corpus, settings: Settings) -> list[Question]:
    questions = load_questions()
    problems = find_problems(questions, indexed_files(corpus, settings))
    if problems:
        raise ValueError("The dataset has problems:\n  " + "\n  ".join(problems))
    return questions


def open_db(settings: Settings) -> EvalDb:
    return EvalDb(settings.data_dir / "repolens.db")


def run(args: argparse.Namespace, corpus: Corpus, settings: Settings) -> None:
    questions = [q for q in checked_questions(corpus, settings) if q.split == args.split]
    unreviewed = sum(q.status != "verified" for q in questions)
    if args.split == "test" and unreviewed:
        raise ValueError(
            f"{unreviewed} of {len(questions)} test questions aren't verified. "
            "Test scores stay locked until you have reviewed them: make review"
        )

    retriever = build_retriever(settings, parse_github_url(corpus.repo), MAIN_MODE)
    retrieval = {}
    for mode in RetrievalMode:
        scores = evaluate_retrieval(retriever, questions, mode)
        retrieval[mode.value] = {
            "average": average(scores),
            "recall@5_by_type": report.recall_by_type(scores, questions),
            "per_question": scores,
        }

    answers: dict[str, list[dict]] = {}
    for mode in args.answer_modes:
        answers[mode.value] = asyncio.run(
            answer_all(retriever, questions, settings.model_copy(update={"retrieval_mode": mode}))
        )

    created_at = datetime.now(UTC).isoformat(timespec="seconds")
    result = {
        "created_at": created_at,
        "split": args.split,
        "unreviewed": unreviewed,
        "questions": {
            "total": len(questions),
            "answerable": sum(q.answerable for q in questions),
        },
        "dataset_fingerprint": fingerprint(questions),
        "corpus": {"repo": parse_github_url(corpus.repo), "sha": corpus.sha},
        "models": {
            "embedding": settings.embed_model,
            "reranker": settings.rerank_model,
            "answer": settings.active_answer_model,
            "judge": settings.active_judge_model,
        },
        "settings": {
            "candidates": settings.retrieval_candidates,
            "rerank_candidates": settings.rerank_candidates,
            "top_k": settings.retrieval_top_k,
            "rrf_k": settings.rrf_k,
            "min_evidence_score": settings.min_evidence_score,
            "answer_effort": settings.answer_effort,
        },
        "environment": report.describe_environment(),
        "retrieval": retrieval,
        "answers": {mode: summarise_answers(records) for mode, records in answers.items()},
    }
    path = report.save(result)
    main_answers = answers.get(MAIN_MODE.value, [])
    run_id = open_db(settings).save_run(created_at, args.split, result, main_answers)
    print(path.read_text())
    print(f"Saved as {path} and as run {run_id} in {settings.data_dir / 'repolens.db'}")


async def answer_all(
    retriever: Retriever, questions: list[Question], settings: Settings
) -> list[dict]:
    db = open_db(settings)
    llm = PacedLLM(build_llm(settings), settings.eval_requests_per_minute)
    evaluator = AnswerEvaluator(retriever, llm, settings, db, RUBRIC.read_text())
    records = []
    print(f"Answering with {settings.active_answer_model}, judging with", end=" ")
    print(f"{settings.active_judge_model}: at most {2 * len(questions)} model calls")
    for number, question in enumerate(questions, start=1):
        try:
            records.append(await with_retries(partial(evaluator.evaluate, question)))
        except LLMError as error:
            raise ValueError(
                f"Stopped at question {number} of {len(questions)} ({question.id}): {error}\n"
                "Finished answers are kept. Run the same command again to resume."
            ) from error
        print(f"  {number}/{len(questions)} {question.id}", flush=True)
    return records


def run_gate(args: argparse.Namespace, corpus: Corpus, settings: Settings) -> None:
    questions = [q for q in checked_questions(corpus, settings) if q.split == "dev"]
    retriever = build_retriever(settings, parse_github_url(corpus.repo), MAIN_MODE)
    scores = evaluate_retrieval(retriever, questions, MAIN_MODE)
    recall = average(scores)["recall@5"] or 0.0
    if args.update:
        gate.save(recall, len(scores), fingerprint(questions), pinned_sha(corpus))
        print(f"Saved baseline: Recall@5 {100 * recall:.1f}% on {len(scores)} questions")
        return
    missed = [id_ for id_, score in scores.items() if score["recall@5"] < 1]
    print(f"Questions with missing evidence in the top 5: {missed or 'none'}")
    print(gate.check(recall, fingerprint(questions), pinned_sha(corpus)))


def run_review(args: argparse.Namespace, corpus: Corpus, settings: Settings) -> None:
    questions = checked_questions(corpus, settings)
    files = indexed_files(corpus, settings)
    repo = parse_github_url(corpus.repo)
    human.review_questions(questions, files, repo, pinned_sha(corpus), save_questions)
    left = sum(q.status == "needs_review" for q in questions)
    rejected = [q.id for q in questions if q.status == "rejected"]
    print(f"\n{left} left to review. Rejected: {rejected or 'none'}")


def run_check(args: argparse.Namespace, corpus: Corpus, settings: Settings) -> None:
    print(f"{len(checked_questions(corpus, settings))} questions, no problems found")


def run_export(args: argparse.Namespace, corpus: Corpus, settings: Settings) -> None:
    run_id, answers = open_db(settings).answers_of_run(args.run_id)
    folder = SCORING / f"run-{run_id}"
    ids = human.export_for_scoring(answers, folder)
    print(f"Wrote {len(ids)} answers to {folder}. Read answers.md and fill in scores.csv.")


def run_agreement(args: argparse.Namespace, corpus: Corpus, settings: Settings) -> None:
    run_id, answers = open_db(settings).answers_of_run(args.run_id)
    result = human.agreement(answers, SCORING / f"run-{run_id}" / "scores.csv")
    for name, values in result.items():
        kappa = "undefined" if values["kappa"] is None else f"{values['kappa']:.2f}"
        print(
            f"{name}: {100 * values['exact_agreement']:.0f}% exact agreement on "
            f"{values['count']} answers, Cohen's kappa {kappa}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m repolens.evals")
    commands = parser.add_subparsers(required=True)

    command = commands.add_parser("check", help="validate the dataset")
    command.set_defaults(action=run_check)

    command = commands.add_parser("run", help="score all retrieval modes, and answers")
    command.add_argument("--split", choices=["dev", "test"], default="dev")
    command.add_argument(
        "--answer-modes",
        nargs="*",
        type=RetrievalMode,
        choices=list(RetrievalMode),
        default=[MAIN_MODE],
        help="modes to generate and judge answers for; pass none for retrieval only",
    )
    command.set_defaults(action=run)

    command = commands.add_parser("gate", help="compare dev Recall@5 with the baseline")
    command.add_argument("--update", action="store_true", help="save a new baseline")
    command.set_defaults(action=run_gate)

    command = commands.add_parser("review", help="verify the questions one by one")
    command.set_defaults(action=run_review)

    for name, action in (("export", run_export), ("agreement", run_agreement)):
        command = commands.add_parser(name)
        command.add_argument("--run-id", type=int, help="default: the latest run with answers")
        command.set_defaults(action=action)

    args = parser.parse_args()
    try:
        args.action(args, load_corpus(CORPUS), Settings())
    except ValueError as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
