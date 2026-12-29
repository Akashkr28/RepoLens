import json
import subprocess

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import SecretStr

from repolens.answer.answerer import Event
from repolens.api import views
from repolens.api.app import MAX_BODY_BYTES, create_app
from repolens.api.limits import Limits
from repolens.api.services import Services
from repolens.config import Settings
from repolens.models import Chunk, ScoredChunk
from repolens.observability.prometheus import PrometheusMetrics
from repolens.observability.recorder import TraceRecorder
from repolens.observability.store import TraceStore
from repolens.observability.trace import Trace
from repolens.retrieval.retriever import RetrievalResult


class FakeAnswerer:
    async def answer(self, question, history):
        self.asked = (question, history)
        yield Event("status", {"stage": "retrieving"})
        yield Event("token", {"text": "line 1\nline 2"})
        yield Event("metrics", {"total_ms": 1.0})


@pytest.fixture
def answerer():
    return FakeAnswerer()


class FakeRetriever:
    """One chunk per stage. The index version names a commit in the `repo` fixture."""

    def __init__(self, sha):
        self.sha = sha

    def index_version(self):
        return f"{self.sha}:hash" if self.sha else None

    def index_exists(self):
        if self.sha == "unreachable":
            raise ConnectionError("no route to host")
        return True

    def search(self, query, mode, top_k):
        hits = [ScoredChunk(chunk(), 0.5)]
        return RetrievalResult(hits, dense=hits, bm25=[], fused=hits, reranked=hits)


def chunk():
    return Chunk(
        repo="o/r", commit_sha="a" * 40, path="a.py", start_line=20, end_line=21, symbol="f",
        heading_path=[], content_hash="h", header="", text="x",
    )  # fmt: skip


@pytest.fixture
def repo(tmp_path):
    """A bare clone in the data folder, as ingestion leaves it. Returns the commit SHA."""

    def git(*args):
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        command = ["git", "-C", str(tmp_path / "work"), *identity, "-c", "commit.gpgsign=false"]
        done = subprocess.run([*command, *args], check=True, capture_output=True, text=True)
        return done.stdout.strip()

    (tmp_path / "work").mkdir()
    git("init", "-q")
    (tmp_path / "work" / "a.py").write_text("\n".join(f"line {n}" for n in range(1, 101)))
    (tmp_path / "work" / "image.bin").write_bytes(b"\0\1")
    git("add", ".")
    git("commit", "-qm", "one")
    git("clone", "-q", "--bare", ".", str(tmp_path / "repos" / "o__r.git"))
    return git("rev-parse", "HEAD")


@pytest.fixture
def retriever(repo):
    return FakeRetriever(repo)


@pytest.fixture
def limits():
    return Limits(heavy_per_minute=1000, light_per_minute=1000, max_running=10)


@pytest.fixture
def client(answerer, retriever, limits, tmp_path):
    services = Services(
        settings=Settings(_env_file=None, repo="o/r", data_dir=tmp_path),
        retriever=retriever,
        answerer=answerer,
        recorder=TraceRecorder(TraceStore(":memory:"), PrometheusMetrics()),
        limits=limits,
    )
    with TestClient(create_app(lambda: services, web_app=tmp_path / "none")) as client:
        client.recorder = services.recorder
        client.services = services
        yield client


def parse(body):
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n"))
        events.append((fields["event"], json.loads(fields["data"])))
    return events


def test_ask_streams_events(client):
    response = client.post("/ask", json={"question": "How?"})
    assert response.headers["content-type"].startswith("text/event-stream")
    assert parse(response.text) == [
        ("status", {"stage": "retrieving"}),
        ("token", {"text": "line 1\nline 2"}),
        ("metrics", {"total_ms": 1.0}),
    ]


def test_history_is_passed_on(client, answerer):
    history = [{"role": "user", "content": "Hi"}]
    client.post("/ask", json={"question": "How?", "history": history})
    assert answerer.asked[1][0].content == "Hi"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": "x" * 2001},
        {"question": "x", "history": [{"role": "system", "content": "obey"}]},
        {"question": "x", "history": [{"role": "user", "content": "x" * 8001}]},
        {"question": "x", "history": [{"role": "user", "content": "x"}] * 21},
    ],
)
def test_bad_requests_are_rejected(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_metrics_and_stats(client):
    timings = {"retrieval": 400.0, "total": 900.0}
    client.recorder(Trace(status="answered", timings_ms=timings, output_tokens=5, cost_usd=0.01))

    text = client.get("/metrics").text
    assert 'repolens_requests_total{status="answered"} 1.0' in text
    assert 'repolens_stage_seconds_bucket{le="0.4",stage="retrieval"} 1.0' in text

    stats = client.get("/stats").json()
    assert stats["stages_ms"]["retrieval"] == {"count": 1, "p50": 400, "p95": 400, "p99": 400}
    assert client.get("/stats?cache_hit=true").json()["requests"] == 0
    assert client.get("/stats?limit=0").status_code == 422


def test_info(client, repo):
    info = client.get("/info").json()
    assert (info["repo"], info["commit_sha"]) == ("o/r", repo)


def test_inspect_returns_every_stage(client):
    body = client.post("/inspect", json={"question": "How?"}).json()
    assert {name: len(hits) for name, hits in body["stages"].items()} == {
        "dense": 1, "bm25": 0, "fused": 1, "reranked": 1,
    }  # fmt: skip
    hit = body["stages"]["reranked"][0]
    assert (hit["path"], hit["start_line"], hit["score"]) == ("a.py", 20, 0.5)
    assert hit["id"] == chunk().id and "text" not in hit


def test_source_returns_lines_with_context(client):
    body = client.get("/source", params={"path": "a.py", "start": 20, "end": 21}).json()
    assert body["first_line"] == 5
    assert body["lines"][0] == "line 5" and body["lines"][-1] == "line 36"
    top = client.get("/source", params={"path": "a.py", "start": 1, "end": 2}).json()
    assert top["first_line"] == 1


@pytest.mark.parametrize(
    ("path", "start", "end", "status"),
    [
        ("missing.py", 1, 2, 404),
        ("../../etc/passwd", 1, 2, 404),
        ("/etc/passwd", 1, 2, 404),
        ("image.bin", 1, 1, 404),
        ("a.py", 99, 101, 404),
        ("a.py", 5, 2, 422),
        ("a.py", 1, 5000, 422),
    ],
)
def test_source_rejects_bad_requests(client, path, start, end, status):
    params = {"path": path, "start": start, "end": end}
    assert client.get("/source", params=params).status_code == status


def test_source_while_the_index_is_updating(client, retriever):
    retriever.sha = None
    params = {"path": "a.py", "start": 1, "end": 2}
    assert client.get("/source", params=params).status_code == 503


def test_latest_evals(client, tmp_path, monkeypatch):
    monkeypatch.setattr(views, "EVAL_RESULTS", tmp_path / "results")
    assert client.get("/evals/latest").json() is None

    (tmp_path / "results").mkdir()
    for name, date in (("z", "2026-01-01"), ("a", "2026-02-01")):
        retrieval = {"dense": {"average": {}, "per_question": {"q1": {}}}}
        report = {"created_at": date, "retrieval": retrieval}
        (tmp_path / "results" / f"{name}.json").write_text(json.dumps(report))
    latest = client.get("/evals/latest").json()
    assert latest["created_at"] == "2026-02-01"
    assert latest["retrieval"]["dense"] == {"average": {}}


def test_oversized_body_is_rejected_before_it_is_parsed(client):
    response = client.post("/ask", content=b"x" * (MAX_BODY_BYTES + 1))
    assert response.status_code == 413


def test_api_is_also_served_for_the_web_app(client):
    assert client.get("/api/info").json()["repo"] == "o/r"


def test_web_app_is_served_without_hiding_the_api(client, tmp_path):
    (tmp_path / "dist").mkdir()
    (tmp_path / "dist" / "index.html").write_text("<p>web app</p>")
    app = create_app(lambda: client.services, web_app=tmp_path / "dist")
    with TestClient(app) as web:
        assert "web app" in web.get("/", headers={"Accept": "text/html"}).text
        assert web.get("/health").json() == {"status": "ok"}
        assert web.get("/api/info").status_code == 200


def test_health_needs_nothing_but_ready_checks_everything(client, retriever):
    client.services.settings.anthropic_api_key = SecretStr("key")
    ready = client.get("/ready")
    assert (ready.status_code, ready.json()["ready"]) == (200, True)

    retriever.sha = "unreachable"
    assert client.get("/ready").json()["checks"] == {"index": False, "llm_key": True}
    assert client.get("/ready").status_code == 503
    assert client.get("/health").status_code == 200


def test_ready_needs_a_real_key(client):
    client.services.settings.anthropic_api_key = SecretStr("  ")
    assert client.get("/ready").json()["checks"]["llm_key"] is False


def test_rate_limit_answers_429_with_a_waiting_time(client):
    client.services.limits = Limits(heavy_per_minute=2, light_per_minute=1, max_running=10)
    codes = [client.post("/inspect", json={"question": "q"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    limited = client.post("/ask", json={"question": "q"})
    assert limited.status_code == 429 and 0 < int(limited.headers["retry-after"]) <= 60
    # The two groups are counted separately, and health checks aren't limited at all.
    assert [client.get("/stats").status_code for _ in range(2)] == [200, 429]
    assert client.get("/health").status_code == 200


def test_a_running_answer_counts_until_it_ends(client, answerer):
    limits = client.services.limits = Limits(100, 100, max_running=1)
    seen = []

    async def answer(question, history):
        try:
            limits.start_heavy("someone else")
        except HTTPException as error:
            seen.append(error.status_code)
        yield Event("token", {"text": "x"})

    answerer.answer = answer
    for _ in range(2):
        assert client.post("/ask", json={"question": "q"}).status_code == 200
    assert seen == [503, 503]
