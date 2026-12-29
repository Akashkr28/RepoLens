"""Real BGE model and real Qdrant. Run with `make test-integration`."""

import math
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pytest

from repolens.config import Settings
from repolens.embedder import BgeEmbedder
from repolens.ingest.chunker import chunk_file
from repolens.ingest.sync import sync_chunks
from repolens.models import SourceFile
from repolens.retrieval.bm25 import encode_query
from repolens.retrieval.reranker import CrossEncoderReranker
from repolens.retrieval.tokenizer import tokenize
from repolens.store import DENSE, ChunkStore, ModelMismatchError, connect

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def bge():
    settings = Settings()
    return BgeEmbedder(settings.embed_model, settings.embed_revision)


@pytest.fixture
def collection():
    client = connect(Settings().qdrant_url)
    name = f"test-{uuid.uuid4()}"
    yield client, name
    client.delete_collection(name)


@pytest.mark.parametrize(
    "lines",
    [
        ["def snake_case(camelCase: int) -> str:", "", "    return f'{x!r}'  # ünïcode 你好"],
        ["x" * 150, "a.b.c.d", "\t<tag attr='1'>"],
    ],
)
def test_line_counts_add_up_with_the_real_tokenizer(bge, lines):
    counter = bge.token_counter()
    assert sum(counter.count_each(lines)) == counter.count("\n".join(lines))


def test_sync_and_search(bge, collection):
    client, name = collection
    store = ChunkStore(client, name)
    store.prepare(bge.name, bge.dimension)
    text = "# Cats\nCats purr when happy.\n# Databases\nAn index speeds up SQL queries."
    chunks = chunk_file(SourceFile("a.md", text), "o/r", "a" * 40, 400, bge.token_counter())

    assert sync_chunks(chunks, store, bge).embedded == 2
    assert sync_chunks(chunks, store, bge).embedded == 0
    moved = [c.model_copy(update={"commit_sha": "b" * 40}) for c in chunks]
    assert sync_chunks(moved, store, bge).metadata_updated == 2

    (query,) = bge.embed_documents(["why is my SELECT statement slow"])
    best = client.query_points(name, query=query, using=DENSE, limit=1).points[0]
    assert best.payload["heading_path"] == ["Databases"]
    assert best.payload["commit_sha"] == "b" * 40

    with pytest.raises(ModelMismatchError):
        store.prepare("other@1", bge.dimension)


def reference_bm25(query, texts):
    """A plain textbook BM25, written without the module under test."""
    docs = [tokenize(t) for t in texts]
    avg = sum(map(len, docs)) / len(docs)
    scores = []
    for doc in docs:
        tf, score = Counter(doc), 0.0
        for term in set(tokenize(query)):
            df = sum(term in d for d in docs)
            idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
            score += idf * tf[term] * 2.2 / (tf[term] + 1.2 * (0.25 + 0.75 * len(doc) / avg))
        scores.append(score)
    return scores


def test_qdrant_scores_equal_textbook_bm25(bge, collection):
    client, name = collection
    store = ChunkStore(client, name)
    store.prepare(bge.name, bge.dimension)
    texts = [
        "Use response_model to filter output",
        "The response has a status code",
        "HTTPException stops the request. HTTPException takes a status_code",
        "Dependencies are declared with Depends",
        "A model describes data. Every model has fields. This text is rather longer than others",
    ]
    chunks = [
        chunk
        for i, text in enumerate(texts)
        for chunk in chunk_file(
            SourceFile(f"{i}.txt", text), "o/r", "a" * 40, 400, bge.token_counter()
        )
    ]
    sync_chunks(chunks, store, bge)

    query = "response model status"
    expected = reference_bm25(query, [c.embed_text for c in chunks])
    hits = store.search_bm25(encode_query(query), 10)

    actual = {hit.chunk.path: hit.score for hit in hits}
    wanted = {c.path: s for c, s in zip(chunks, expected, strict=True) if s > 0}
    assert actual == pytest.approx(wanted, rel=1e-4)


def test_reranker_prefers_the_relevant_text():
    settings = Settings()
    reranker = CrossEncoderReranker(settings.rerank_model, settings.rerank_revision)
    good, bad = reranker.score("how to allow CORS", ["Add CORSMiddleware to the app", "Cats purr"])
    assert good > bad


def test_many_searches_at_once_all_succeed(bge, collection):
    client, name = collection
    store = ChunkStore(client, name)
    store.prepare(bge.name, bge.dimension)
    chunks = chunk_file(SourceFile("a.md", "# A\ntext"), "o/r", "a" * 40, 400, bge.token_counter())
    sync_chunks(chunks, store, bge)
    query = encode_query("text")
    with ThreadPoolExecutor(20) as pool:
        results = list(pool.map(lambda _: store.search_bm25(query, 5), range(2000)))
    assert all(len(hits) == 1 for hits in results)
