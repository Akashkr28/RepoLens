"""The golden questions: loading, saving, and checking them against the pinned commit."""

import hashlib
from collections import Counter
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, model_validator

GOLDEN = Path("evals/datasets/golden.jsonl")

QuestionType = Literal["docs", "code", "multi_file", "unanswerable"]
Split = Literal["dev", "test"]


class LineRange(BaseModel):
    path: str
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)


class Evidence(LineRange):
    """Lines that answer the question, or one part of it.

    Finding any one of the alternatives is as good as finding these lines.
    """

    alternatives: list[LineRange] = []

    @property
    def accepted(self) -> list[LineRange]:
        return [self, *self.alternatives]


class Question(BaseModel):
    id: str
    question: str
    type: QuestionType
    split: Split
    status: Literal["needs_review", "verified", "rejected"]
    expected: list[Evidence]
    reference_answer: str
    note: str = ""

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"

    @model_validator(mode="after")
    def _evidence_fits_the_type(self) -> "Question":
        files = {evidence.path for evidence in self.expected}
        if self.answerable != bool(files):
            raise ValueError(f"{self.id}: only answerable questions have expected lines")
        if self.type == "multi_file" and len(files) < 2:
            raise ValueError(f"{self.id}: a multi_file question needs two files")
        return self


def load_questions(path: Path = GOLDEN) -> list[Question]:
    questions = [Question.model_validate_json(line) for line in path.read_text().splitlines()]
    repeated = [id_ for id_, count in Counter(q.id for q in questions).items() if count > 1]
    if repeated:
        raise ValueError(f"Repeated question IDs: {repeated}")
    return questions


def save_questions(questions: list[Question], path: Path = GOLDEN) -> None:
    path.write_text("".join(q.model_dump_json(exclude_defaults=True) + "\n" for q in questions))


def fingerprint(questions: list[Question]) -> str:
    """Changes when the content that affects scores changes, but not when a review is recorded."""
    content = "\n".join(q.model_dump_json(exclude={"status", "note"}) for q in questions)
    return hashlib.sha256(content.encode()).hexdigest()[:16]


def find_problems(questions: list[Question], files: dict[str, str]) -> list[str]:
    """Check that the expected lines exist in the indexed files and aren't blank."""
    problems = []
    for question in questions:
        for evidence in [r for e in question.expected for r in e.accepted]:
            where = f"{question.id}: {evidence.path}:{evidence.start_line}-{evidence.end_line}"
            if evidence.path not in files:
                problems.append(f"{where} is not an indexed file")
                continue
            lines = files[evidence.path].split("\n")
            if not evidence.start_line <= evidence.end_line <= len(lines):
                problems.append(f"{where} is outside the file ({len(lines)} lines)")
            elif not "".join(lines[evidence.start_line - 1 : evidence.end_line]).strip():
                problems.append(f"{where} is blank")
    return problems
