"""A hard daily limit on LLM spending, for a public demo.

Before each call, the most it could cost is reserved. Afterwards the reservation is replaced by the
real cost. Requests running at the same time therefore can't exceed the limit together, and a crash
leaves the reservation in place, which errs on the safe side.
"""

import sqlite3
from collections.abc import AsyncGenerator, Callable
from contextlib import aclosing
from datetime import UTC, datetime
from pathlib import Path

from repolens.answer.llm import LLM, LLMEnd, LLMError, LLMRequest
from repolens.config import Price

# Tokens that the API adds around the messages.
OVERHEAD_TOKENS = 200


def today() -> str:
    return datetime.now(UTC).date().isoformat()


class SpendLedger:
    """Spending per UTC day, in SQLite so that a restart doesn't reset it."""

    def __init__(self, path: Path | str, daily_cap_usd: float, day: Callable[[], str] = today):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS daily_spend (day TEXT PRIMARY KEY, usd REAL)")
        self._cap = daily_cap_usd
        self._day = day

    def reserve(self, usd: float) -> str | None:
        """Return the day it was booked on, or None if it would exceed the cap."""
        day = self._day()
        with self._db:
            self._db.execute("INSERT OR IGNORE INTO daily_spend VALUES (?, 0)", (day,))
            # Check and update in one statement, so two servers can't both take the last dollar.
            booked = self._db.execute(
                "UPDATE daily_spend SET usd = usd + ? WHERE day = ? AND usd + ? <= ?",
                (usd, day, usd, self._cap),
            )
        return day if booked.rowcount else None

    def settle(self, day: str, reserved: float, actual: float) -> None:
        with self._db:
            self._db.execute(
                "UPDATE daily_spend SET usd = usd - ? + ? WHERE day = ?", (reserved, actual, day)
            )

    def spent(self) -> float:
        row = self._db.execute(
            "SELECT usd FROM daily_spend WHERE day = ?", (self._day(),)
        ).fetchone()
        return row[0] if row else 0.0


class CappedLLM:
    def __init__(self, llm: LLM, ledger: SpendLedger, prices: dict[str, Price]):
        self._llm = llm
        self._ledger = ledger
        self._prices = prices

    async def stream(self, request: LLMRequest) -> AsyncGenerator[str | LLMEnd, None]:
        price = self._prices[request.model]
        reserved = highest_cost(request, price)
        day = self._ledger.reserve(reserved)
        if day is None:
            raise LLMError(
                "This demo has reached its spending limit for today. It resets at midnight UTC. "
                "The Inspector still works, because it doesn't use the language model."
            )
        received = False
        try:
            async with aclosing(self._llm.stream(request)) as stream:
                async for item in stream:
                    received = True
                    if isinstance(item, LLMEnd):
                        self._ledger.settle(day, reserved, _cost(item, price))
                    yield item
        except LLMError as error:
            # Otherwise an outage would use up the day's budget without a single answer.
            if not received and not error.maybe_billed:
                self._ledger.settle(day, reserved, 0.0)
            raise


def highest_cost(request: LLMRequest, price: Price) -> float:
    """An upper limit. A token is at least one byte, so bytes can't undercount tokens."""
    texts = [request.system, *(message["content"] for message in request.messages)]
    input_tokens = sum(len(text.encode()) for text in texts) + OVERHEAD_TOKENS
    return _cost(LLMEnd(None, input_tokens, request.max_tokens), price)


def _cost(usage: LLMEnd, price: Price) -> float:
    return (usage.input_tokens * price.input + usage.output_tokens * price.output) / 1_000_000
