"""Request traces in SQLite, and the statistics behind GET /stats."""

import json
import sqlite3
from collections import Counter
from pathlib import Path

from repolens.observability.timing import summarise
from repolens.observability.trace import STAGES, Trace

# Questions aren't stored, since they can contain private information.
SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    request_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    mode TEXT NOT NULL,
    model TEXT,
    timings_ms TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd REAL,
    cache_hit INTEGER NOT NULL,
    retrieved_ids TEXT NOT NULL,
    cited_ids TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS traces_by_time ON traces (created_at);
"""


class TraceStore:
    def __init__(self, path: Path | str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        # Used from the server's event loop only, but created before the loop's thread is known.
        self._db = sqlite3.connect(path, check_same_thread=False)
        # Readers don't block the writer, so /stats can't delay a request.
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def save(self, trace: Trace) -> None:
        with self._db:
            self._db.execute(
                "INSERT INTO traces VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    trace.request_id, trace.created_at, trace.status, trace.mode, trace.model,
                    json.dumps(trace.timings_ms), trace.input_tokens, trace.output_tokens,
                    trace.cost_usd, trace.cache_hit, json.dumps(trace.retrieved_ids),
                    json.dumps(trace.cited_ids),
                ),
            )  # fmt: skip

    def stats(self, limit: int = 1000, cache_hit: bool | None = None) -> dict:
        """Summarise the latest requests. Cached and uncached ones can be looked at separately."""
        where, values = ("WHERE cache_hit = ?", [cache_hit]) if cache_hit is not None else ("", [])
        rows = self._db.execute(
            "SELECT status, timings_ms, cost_usd, cache_hit, output_tokens FROM traces "
            f"{where} ORDER BY created_at DESC LIMIT ?",
            [*values, limit],
        ).fetchall()
        timings = [json.loads(row[1]) for row in rows]
        by_stage = {stage: [t[stage] for t in timings if stage in t] for stage in STAGES}
        # Only requests that called a model, so refusals without a call don't lower the average.
        costs = [row[2] for row in rows if row[4] and row[2] is not None]
        return {
            "requests": len(rows),
            "statuses": dict(Counter(row[0] for row in rows)),
            "cache_hit_rate": sum(row[3] for row in rows) / len(rows) if rows else None,
            "stages_ms": {stage: summarise(v) for stage, v in by_stage.items() if v},
            "cost_usd": {
                "total": sum(costs),
                "mean_per_model_call_request": sum(costs) / len(costs) if costs else None,
                "requests_with_unknown_cost": sum(row[2] is None for row in rows),
            },
        }
