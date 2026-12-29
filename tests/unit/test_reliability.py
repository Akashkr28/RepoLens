import json
import logging

import httpx
import pytest
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from repolens.observability.logs import JsonFormatter
from repolens.observability.prometheus import PrometheusMetrics
from repolens.observability.recorder import TraceRecorder
from repolens.observability.store import TraceStore
from repolens.observability.trace import Trace
from repolens.retrieval.bm25 import encode_query
from repolens.retry import with_backoff
from repolens.store import ChunkStore


def failing(times, error):
    """Fails the given number of times, then returns "ok"."""
    calls = []

    def work():
        calls.append(1)
        if len(calls) <= times:
            raise error
        return "ok"

    work.calls = calls
    return work


def test_backoff_waits_longer_each_time():
    waits = []
    assert with_backoff(failing(2, OSError()), lambda e: True, sleep=waits.append) == "ok"
    assert 0.05 <= waits[0] <= 0.15 and 0.1 <= waits[1] <= 0.3


def test_backoff_gives_up():
    work = failing(9, OSError("down"))
    with pytest.raises(OSError, match="down"):
        with_backoff(work, lambda e: True, sleep=lambda _: None)
    assert len(work.calls) == 3


def test_errors_that_would_repeat_are_not_retried():
    work = failing(1, ValueError())
    with pytest.raises(ValueError):
        with_backoff(work, lambda e: isinstance(e, OSError))
    assert len(work.calls) == 1


def response_error(status):
    return UnexpectedResponse(status, "x", b"", httpx.Headers())


@pytest.mark.parametrize(
    ("error", "calls"),
    [(ResponseHandlingException(OSError()), 3), (response_error(503), 3), (response_error(404), 1)],
)
def test_searches_retry_only_temporary_qdrant_errors(monkeypatch, error, calls):
    monkeypatch.setattr("repolens.retry.time.sleep", lambda _: None)
    monkeypatch.setattr("repolens.retry.random.uniform", lambda *_: 0)

    class FailingClient:
        calls = 0

        def query_points(self, *args, **kwargs):
            self.calls += 1
            raise error

    client = FailingClient()
    with pytest.raises(type(error)):
        ChunkStore(client, "c").search_bm25(encode_query("text"), 5)
    assert client.calls == calls


def format_json(**extra):
    record = logging.LogRecord("repolens", logging.INFO, "f.py", 1, "hello %s", ("you",), None)
    vars(record).update(extra)
    return JsonFormatter().format(record)


def test_log_lines_are_json_with_extra_fields():
    line = format_json(request_id="r1", timings_ms={"total": 5}, path=OSError("odd\nvalue"))
    assert "\n" not in line
    entry = json.loads(line)
    assert (entry["message"], entry["level"]) == ("hello you", "INFO")
    assert (entry["request_id"], entry["timings_ms"]) == ("r1", {"total": 5})
    assert "args" not in entry


def test_log_lines_hold_the_exception():
    try:
        1 / 0  # noqa: B018
    except ZeroDivisionError as error:
        entry = json.loads(format_json(exc_info=(type(error), error, error.__traceback__)))
    assert "ZeroDivisionError" in entry["exception"]


def test_each_request_is_logged_without_its_question(caplog):
    caplog.set_level(logging.INFO)
    recorder = TraceRecorder(TraceStore(":memory:"), PrometheusMetrics())
    recorder(Trace(status="answered", search_query="my secret", degraded=True))
    (record,) = [r for r in caplog.records if r.message == "request finished"]
    assert record.status == "answered" and record.degraded
    assert "secret" not in JsonFormatter().format(record)
    assert "repolens_degraded_requests_total 1.0" in recorder.metrics.render().decode()
