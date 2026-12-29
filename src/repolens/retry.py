"""Retries with exponential backoff."""

import logging
import random
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)


def with_backoff[T](
    work: Callable[[], T],
    should_retry: Callable[[Exception], bool],
    attempts: int = 3,
    first_wait: float = 0.1,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call `work` until it succeeds. Only use this for work that is safe to repeat."""
    for attempt in range(1, attempts + 1):
        try:
            return work()
        except Exception as error:
            if attempt == attempts or not should_retry(error):
                raise
            # The random part keeps clients that failed together from retrying together.
            wait = first_wait * 2 ** (attempt - 1) * random.uniform(0.5, 1.5)
            logger.warning("Attempt %d failed, retrying in %.2fs: %s", attempt, wait, error)
            sleep(wait)
    raise AssertionError("unreachable")
