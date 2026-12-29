"""Protection against too many requests, from one client or from all of them."""

import ipaddress
import math
import time
from collections import deque
from collections.abc import AsyncIterator, Callable

from fastapi import HTTPException, Request

WINDOW_SECONDS = 60
MAX_CLIENTS = 10_000


class RateLimiter:
    """Allows `limit` requests per client in any 60 seconds. Counts in memory, per server."""

    def __init__(self, limit: int, clock: Callable[[], float] = time.monotonic):
        self._limit = limit
        self._clock = clock
        self._requests: dict[str, deque[float]] = {}

    def seconds_to_wait(self, client: str) -> float:
        """Record a request and return 0, or return how long the client has to wait."""
        now = self._clock()
        if client not in self._requests and len(self._requests) >= MAX_CLIENTS:
            self._forget_idle(now)
        recent = self._requests.setdefault(client, deque())
        while recent and recent[0] <= now - WINDOW_SECONDS:
            recent.popleft()
        if len(recent) >= self._limit:
            return recent[0] + WINDOW_SECONDS - now
        recent.append(now)
        return 0

    def _forget_idle(self, now: float) -> None:
        self._requests = {
            client: times
            for client, times in self._requests.items()
            if times and times[-1] > now - WINDOW_SECONDS
        }


class Limits:
    def __init__(self, heavy_per_minute: int, light_per_minute: int, max_running: int):
        self._heavy = RateLimiter(heavy_per_minute)
        self._light = RateLimiter(light_per_minute)
        self._max_running = max_running
        self._running = 0

    def check_light(self, client: str) -> None:
        _reject_if_limited(self._light, client)

    def start_heavy(self, client: str) -> None:
        # Reranking uses the whole CPU, so extra requests would only make everyone wait longer.
        if self._running >= self._max_running:
            raise HTTPException(
                503, "The server is busy. Try again in a few seconds.", {"Retry-After": "5"}
            )
        _reject_if_limited(self._heavy, client)
        self._running += 1

    def finish_heavy(self) -> None:
        self._running -= 1


async def heavy(request: Request) -> AsyncIterator[None]:
    """For endpoints that search or call the LLM. Counts as running until the response ends."""
    limits: Limits = request.app.state.services.limits
    limits.start_heavy(client_key(request))
    try:
        yield
    finally:
        limits.finish_heavy()


async def light(request: Request) -> None:
    request.app.state.services.limits.check_light(client_key(request))


def client_key(request: Request) -> str:
    """The client's address. An IPv6 user usually has a whole /64 network, which counts as one."""
    host = request.client.host if request.client else "unknown"
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host
    if address.version == 6:
        return str(ipaddress.ip_network((address, 64), strict=False))
    return host


def _reject_if_limited(limiter: RateLimiter, client: str) -> None:
    wait = limiter.seconds_to_wait(client)
    if wait > 0:
        seconds = str(math.ceil(wait))
        raise HTTPException(
            429, f"Too many requests. Try again in {seconds} seconds.", {"Retry-After": seconds}
        )
