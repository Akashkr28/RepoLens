"""Real BGE model and real Qdrant. Run with `make test-integration`."""

import uuid

import pytest
from qdrant_client import QdrantClient

from repolens.config import Settings
from repolens.embedder import BgeEmbedder
from repolens.ingest.chunker import chunk_file
from repolens.ingest.sync import sync_chunks
from repolens.models import SourceFile
from repolens.store import DENSE, ChunkStore, ModelMismatchError

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def bge():
    settings = Settings()
    return BgeEmbedder(settings.embed_model, settings.embed_revision)


@pytest.fixture
def collection():
    client = QdrantClient(url=Settings().qdrant_url)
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
