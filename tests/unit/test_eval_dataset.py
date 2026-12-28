from collections import Counter

import pytest
from pydantic import ValidationError

from repolens.evals.dataset import (
    Question,
    find_problems,
    fingerprint,
    load_questions,
    save_questions,
)


def question(**changes):
    values = {
        "id": "q1", "question": "Why?", "type": "code", "split": "dev", "status": "needs_review",
        "expected": [{"path": "a.py", "start_line": 1, "end_line": 2}], "reference_answer": "So.",
    }  # fmt: skip
    return Question.model_validate(values | changes)


def test_golden_dataset_has_the_agreed_shape():
    questions = load_questions()
    assert Counter(q.type for q in questions) == {
        "docs": 20, "code": 20, "multi_file": 10, "unanswerable": 10,
    }  # fmt: skip
    assert Counter(q.split for q in questions) == {"dev": 20, "test": 40}
    assert Counter(q.type for q in questions if q.split == "dev") == {
        "docs": 7, "code": 7, "multi_file": 3, "unanswerable": 3,
    }  # fmt: skip
    assert len({q.question for q in questions}) == 60


@pytest.mark.parametrize(
    "changes", [{"type": "unanswerable"}, {"expected": []}, {"type": "multi_file"}]
)
def test_evidence_must_fit_the_type(changes):
    with pytest.raises(ValidationError):
        question(**changes)


@pytest.mark.parametrize(
    ("files", "problem"),
    [
        ({"a.py": "x\ny"}, None),
        ({}, "not an indexed file"),
        ({"a.py": "x"}, "outside the file"),
        ({"a.py": "\n \nz"}, "blank"),
    ],
)
def test_expected_lines_are_checked_against_the_files(files, problem):
    problems = find_problems([question()], files)
    assert problem in problems[0] if problem else problems == []


def test_saving_and_loading(tmp_path):
    path = tmp_path / "q.jsonl"
    questions = [question(), question(id="q2", note="é")]
    save_questions(questions, path)
    assert load_questions(path) == questions


def test_repeated_ids_are_rejected(tmp_path):
    path = tmp_path / "q.jsonl"
    save_questions([question(), question()], path)
    with pytest.raises(ValueError, match="q1"):
        load_questions(path)


def test_fingerprint_ignores_reviews_but_not_content():
    before = fingerprint([question()])
    assert fingerprint([question(status="verified")]) == before
    assert fingerprint([question(reference_answer="Other.")]) != before
