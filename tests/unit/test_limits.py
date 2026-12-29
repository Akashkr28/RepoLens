from types import SimpleNamespace as Obj

import pytest

from repolens.api import limits
from repolens.api.limits import RateLimiter, client_key


class Clock:
    now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def test_window_slides(clock):
    limiter = RateLimiter(2, clock)
    assert limiter.seconds_to_wait("a") == 0
    clock.now += 40
    assert limiter.seconds_to_wait("a") == 0
    assert limiter.seconds_to_wait("a") == 20
    clock.now += 20
    assert limiter.seconds_to_wait("a") == 0
    assert limiter.seconds_to_wait("a") == 40


def test_rejected_requests_do_not_extend_the_wait(clock):
    limiter = RateLimiter(1, clock)
    limiter.seconds_to_wait("a")
    clock.now += 59
    for _ in range(100):
        assert limiter.seconds_to_wait("a") == 1
    clock.now += 1
    assert limiter.seconds_to_wait("a") == 0


def test_clients_are_counted_separately(clock):
    limiter = RateLimiter(1, clock)
    assert limiter.seconds_to_wait("a") == limiter.seconds_to_wait("b") == 0


def test_idle_clients_are_forgotten(clock, monkeypatch):
    monkeypatch.setattr(limits, "MAX_CLIENTS", 3)
    limiter = RateLimiter(1, clock)
    for client in ("a", "b", "c"):
        limiter.seconds_to_wait(client)
    clock.now += 61
    limiter.seconds_to_wait("d")
    assert set(limiter._requests) == {"d"}


@pytest.mark.parametrize(
    ("host", "key"),
    [
        ("203.0.113.7", "203.0.113.7"),
        ("2001:db8:1:2:3:4:5:6", "2001:db8:1:2::/64"),
        ("2001:db8:1:2::99", "2001:db8:1:2::/64"),
        ("testclient", "testclient"),
    ],
)
def test_client_key(host, key):
    assert client_key(Obj(client=Obj(host=host))) == key


def test_client_key_without_an_address():
    assert client_key(Obj(client=None)) == "unknown"
