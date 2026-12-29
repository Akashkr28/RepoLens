"""Stage timings and percentiles."""

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def timed(timings: dict[str, float], stage: str) -> Iterator[None]:
    """Store how long the block took, in milliseconds, even if it fails."""
    started = time.perf_counter()
    try:
        yield
    finally:
        timings[stage] = elapsed_ms(started)


def elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def percentile(values: list[float], percent: float) -> float:
    """Nearest-rank percentile: always a value that was really measured, never interpolated."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percent / 100 * len(ordered)) - 1)]


def summarise(values: list[float]) -> dict[str, float]:
    return {"count": len(values)} | {f"p{p}": percentile(values, p) for p in (50, 95, 99)}
