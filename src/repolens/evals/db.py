"""SQLite storage for eval runs, and for model replies so that a stopped run can resume."""

import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS eval_runs (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    split TEXT NOT NULL,
    report TEXT NOT NULL,
    answers TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


class EvalDb:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path)
        self._db.executescript(SCHEMA)

    def get(self, key: str) -> Any | None:
        row = self._db.execute("SELECT value FROM eval_cache WHERE key = ?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key: str, value: Any) -> None:
        with self._db:
            self._db.execute(
                "INSERT OR REPLACE INTO eval_cache VALUES (?, ?)", (key, json.dumps(value))
            )

    def save_run(self, created_at: str, split: str, report: dict, answers: list[dict]) -> int:
        with self._db:
            cursor = self._db.execute(
                "INSERT INTO eval_runs (created_at, split, report, answers) VALUES (?, ?, ?, ?)",
                (created_at, split, json.dumps(report), json.dumps(answers)),
            )
        return cursor.lastrowid or 0

    def answers_of_run(self, run_id: int | None = None) -> tuple[int, list[dict]]:
        """Return the judged answers of one run, or of the latest run that has any."""
        where, values = ("id = ?", (run_id,)) if run_id else ("answers != '[]'", ())
        row = self._db.execute(
            f"SELECT id, answers FROM eval_runs WHERE {where} ORDER BY id DESC LIMIT 1", values
        ).fetchone()
        if row is None:
            raise ValueError("No such eval run with answers")
        return row[0], json.loads(row[1])
