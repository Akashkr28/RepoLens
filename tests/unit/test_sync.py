import pytest
from qdrant_client import models

from repolens.ingest.chunker import chunk_file
from repolens.ingest.sync import SyncResult, sync_chunks
from repolens.models import SourceFile
from repolens.store import BM25, DENSE, ModelMismatchError

OLD, NEW = "a" * 40, "b" * 40
FILES = {"a.py": "def f(): ...\ndef g(): ...", "b.md": "# B\ntext"}


@pytest.fixture
def sync(store, embedder, counter):
    store.prepare(embedder.name, embedder.dimension)

    def run(files, sha=OLD):
        chunks = [
            chunk
            for path, text in files.items()
            for chunk in chunk_file(SourceFile(path, text), "o/r", sha, 100, counter)
        ]
        embedder.embedded.clear()
        return sync_chunks(chunks, store, embedder)

    return run


def stored(store):
    return {(c.path, c.symbol): c for c in store.load_all().values()}


def test_second_run_embeds_nothing(sync, embedder):
    assert sync(FILES) == SyncResult(embedded=3, metadata_updated=0, unchanged=0, deleted=0)
    assert sync(FILES) == SyncResult(embedded=0, metadata_updated=0, unchanged=3, deleted=0)
    assert embedder.embedded == []


def test_edit_embeds_only_the_changed_chunk(sync, store, embedder):
    sync(FILES)
    result = sync(FILES | {"a.py": "def f(): ...\ndef g(): return 1"})
    assert result == SyncResult(embedded=1, metadata_updated=0, unchanged=2, deleted=1)
    assert len(embedder.embedded) == 1 and "return 1" in embedder.embedded[0]
    assert stored(store)["a.py", "g"].text == "def g(): return 1"


def test_moved_code_gets_new_lines_without_embedding(sync, store, client):
    sync(FILES)
    vectors = {p.id: p.vector for p in client.scroll("test", with_vectors=True)[0]}
    result = sync(FILES | {"a.py": "\n\n" + FILES["a.py"]})
    assert result == SyncResult(embedded=0, metadata_updated=2, unchanged=1, deleted=0)
    assert stored(store)["a.py", "f"].start_line == 3
    assert {p.id: p.vector for p in client.scroll("test", with_vectors=True)[0]} == vectors
    assert all(DENSE in v for v in vectors.values())


def test_new_commit_updates_the_sha_everywhere(sync, store):
    sync(FILES)
    result = sync(FILES, sha=NEW)
    assert (result.embedded, result.metadata_updated) == (0, 3)
    assert {c.commit_sha for c in store.load_all().values()} == {NEW}


def test_deleted_file_is_removed(sync, store):
    sync(FILES)
    assert sync({"b.md": FILES["b.md"]}).deleted == 2
    assert {path for path, _ in stored(store)} == {"b.md"}


def test_interrupted_run_deletes_nothing_and_resumes(sync, store, embedder, monkeypatch):
    sync(FILES)
    with monkeypatch.context() as patch:
        patch.setattr(embedder, "embed_documents", lambda texts: 1 / 0)
        with pytest.raises(ZeroDivisionError):
            sync({"c.md": "# C\nnew"})
    assert store.count() == 3
    sync({"c.md": "# C\nnew"})
    assert {path for path, _ in stored(store)} == {"c.md"}


def test_empty_input_does_not_wipe_the_index(sync, store):
    sync(FILES)
    with pytest.raises(ValueError, match="Refusing"):
        sync({})
    assert store.count() == 3


def test_changing_the_model_needs_a_rebuild(sync, store):
    sync(FILES)
    with pytest.raises(ModelMismatchError):
        store.prepare("other@1", 4)
    store.prepare("other@1", 4, rebuild=True)
    assert store.count() == 0


def vectors(client):
    return {p.id: p.vector for p in client.scroll("test", with_vectors=True)[0]}


def test_every_chunk_has_both_vectors(sync, client):
    sync(FILES)
    assert all(set(v) == {DENSE, BM25} for v in vectors(client).values())


def test_small_length_drift_keeps_bm25_vectors(sync, store):
    sync(FILES)
    saved = store.metadata()["bm25_avg_len"]
    assert sync(FILES | {"a.py": "def f(): ...\ndef h(): ..."}).bm25_rewritten == 0
    assert store.metadata()["bm25_avg_len"] == saved


def test_large_length_drift_rewrites_bm25_but_not_dense(sync, client, embedder):
    sync(FILES)
    before = vectors(client)
    result = sync(FILES | {"c.md": "# C\n" + "many more words here " * 20})
    after = vectors(client)
    assert result.bm25_rewritten == 3 and len(embedder.embedded) == 1
    assert all(after[i][DENSE] == before[i][DENSE] for i in before)
    assert all(after[i][BM25].values != before[i][BM25].values for i in before)


def test_new_bm25_version_rewrites_vectors(sync, store):
    sync(FILES)
    store.save_metadata({"bm25_version": 0})
    assert sync(FILES).bm25_rewritten == 3
    assert sync(FILES).bm25_rewritten == 0


def test_phase_1_index_is_upgraded_without_embedding(store, client, embedder, counter):
    chunks = chunk_file(SourceFile("a.py", FILES["a.py"]), "o/r", OLD, 100, counter)
    client.create_collection(
        "test",
        vectors_config={DENSE: models.VectorParams(size=4, distance=models.Distance.COSINE)},
        metadata={"embed_model": embedder.name},
    )
    points = [
        models.PointStruct(id=c.id, vector={DENSE: [1, 2, 3, 4]}, payload=c.model_dump())
        for c in chunks
    ]
    client.upsert("test", points)

    store.prepare(embedder.name, embedder.dimension)
    result = sync_chunks(chunks, store, embedder)

    assert (result.embedded, result.bm25_rewritten) == (0, 2)
    assert all(set(v) == {DENSE, BM25} for v in vectors(client).values())
