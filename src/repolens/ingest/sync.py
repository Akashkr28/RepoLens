"""Make the index match a list of chunks, embedding only the ones it doesn't have yet."""

from collections.abc import Callable
from dataclasses import dataclass
from itertools import batched

from repolens.embedder import Embedder
from repolens.models import Chunk
from repolens.store import ChunkStore

EMBED_BATCH = 256


@dataclass(frozen=True)
class SyncResult:
    embedded: int
    metadata_updated: int
    unchanged: int
    deleted: int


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

    # Written batch by batch, so an interrupted run resumes where it stopped.
    done = 0
    for batch in batched(new, EMBED_BATCH):
        store.insert(list(batch), embedder.embed_documents([c.embed_text for c in batch]))
        done += len(batch)
        on_progress(done, len(new))
    store.update_metadata(moved)
    # Last, so a crash leaves extra chunks rather than missing ones.
    store.delete(stale)

    unchanged = len(wanted) - len(new) - len(moved)
    return SyncResult(len(new), len(moved), unchanged, len(stale))
