"""Make the index match a list of chunks, embedding only the ones it doesn't have yet."""

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from itertools import batched

from repolens.embedder import Embedder
from repolens.models import Chunk
from repolens.retrieval.bm25 import BM25_VERSION, average_length, encode_document
from repolens.store import ChunkStore

EMBED_BATCH = 256
# How far the average chunk length may drift before every BM25 vector is rewritten.
MAX_LENGTH_DRIFT = 0.1


@dataclass(frozen=True)
class SyncResult:
    embedded: int
    metadata_updated: int
    unchanged: int
    deleted: int
    bm25_rewritten: int = 0


def sync_chunks(
    chunks: list[Chunk],
    store: ChunkStore,
    embedder: Embedder,
    on_progress: Callable[[int, int], None] = lambda done, total: None,
) -> SyncResult:
    if not chunks:
        raise ValueError("No chunks to index. Refusing to empty the index; check the filters.")

    wanted = {chunk.id: chunk for chunk in chunks}
    stored = store.load_all()

    new = [chunk for id_, chunk in wanted.items() if id_ not in stored]
    moved = [chunk for id_, chunk in wanted.items() if id_ in stored and stored[id_] != chunk]
    stale = [id_ for id_ in stored if id_ not in wanted]

    avg_len, bm25_is_current = _bm25_state(chunks, store)

    # Stops caching until the new version is saved at the end.
    store.save_metadata({"index_version": ""})

    # Written batch by batch, so an interrupted run resumes where it stopped.
    done = 0
    for batch in batched(new, EMBED_BATCH):
        texts = [chunk.embed_text for chunk in batch]
        sparse = [encode_document(text, avg_len) for text in texts]
        store.insert(list(batch), embedder.embed_documents(texts), sparse)
        done += len(batch)
        on_progress(done, len(new))
    store.update_metadata(moved)
    kept = [] if bm25_is_current else [c for id_, c in wanted.items() if id_ in stored]
    store.update_bm25({c.id: encode_document(c.embed_text, avg_len) for c in kept})
    # Last, so a crash leaves extra chunks rather than missing ones.
    store.delete(stale)
    # After all vectors are written, so an interrupted rewrite is repeated on the next run.
    store.save_metadata(
        {
            "bm25_version": BM25_VERSION,
            "bm25_avg_len": avg_len,
            "index_version": _index_version(chunks),
        }
    )

    unchanged = len(wanted) - len(new) - len(moved)
    return SyncResult(len(new), len(moved), unchanged, len(stale), len(kept))


def _index_version(chunks: list[Chunk]) -> str:
    """The commit SHA, plus a hash of the chunks: filters can change them at the same commit."""
    ids = "".join(sorted(chunk.id for chunk in chunks))
    return f"{chunks[0].commit_sha}:{hashlib.sha256(ids.encode()).hexdigest()[:12]}"


def _bm25_state(chunks: list[Chunk], store: ChunkStore) -> tuple[float, bool]:
    """Return the average length to use, and whether the stored BM25 vectors already match it.

    Every BM25 weight depends on the average chunk length, so a strict update would rewrite the
    whole index after any edit. Small drift barely changes scores, so we keep the old average.
    """
    current = average_length([chunk.embed_text for chunk in chunks])
    metadata = store.metadata()
    saved = metadata.get("bm25_avg_len")
    if metadata.get("bm25_version") != BM25_VERSION or not saved:
        return current, False
    if abs(current - saved) / saved > MAX_LENGTH_DRIFT:
        return current, False
    return saved, True
