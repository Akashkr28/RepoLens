"""Everything that talks to Qdrant. One collection per repo."""

from collections.abc import Callable
from itertools import batched

import httpx
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

from repolens.models import Chunk, ScoredChunk
from repolens.retrieval.bm25 import SparseVector
from repolens.retry import with_backoff

DENSE = "dense"
BM25 = "bm25"
WRITE_BATCH = 256


class ModelMismatchError(RuntimeError):
    pass


def connect(url: str, timeout_seconds: int = 60) -> QdrantClient:
    """Open a client that reuses connections.

    For localhost the client library turns reuse off. Every search then opens a connection, and
    with many at once some fail with "Bad file descriptor" or time out. Idle connections are
    dropped after 2 seconds, before the server closes them.
    """
    limits = httpx.Limits(max_connections=100, max_keepalive_connections=32, keepalive_expiry=2)
    return QdrantClient(url=url, timeout=timeout_seconds, limits=limits)


def collection_name(repo: str) -> str:
    return "repolens__" + repo.lower().replace("/", "__")


def _is_temporary(error: Exception) -> bool:
    """Connection problems and server errors. A wrong request would fail again."""
    if isinstance(error, UnexpectedResponse):
        return error.status_code is not None and error.status_code >= 500
    return isinstance(error, ResponseHandlingException)


def _retry[T](read: Callable[[], T]) -> T:
    """Only for reads. Writes happen during ingestion, which can simply be run again."""
    return with_backoff(read, _is_temporary)


class ChunkStore:
    def __init__(self, client: QdrantClient, collection: str):
        self._client = client
        self._collection = collection

    def prepare(self, embed_model: str, dimension: int, rebuild: bool = False) -> None:
        """Create the collection, or check that the existing one uses the same model."""
        exists = self._client.collection_exists(self._collection)
        if exists and rebuild:
            self._client.delete_collection(self._collection)
            exists = False
        if not exists:
            self._client.create_collection(
                self._collection,
                vectors_config={
                    DENSE: models.VectorParams(size=dimension, distance=models.Distance.COSINE)
                },
                sparse_vectors_config={
                    BM25: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
                metadata={"embed_model": embed_model},
            )
            return
        metadata = self.metadata()
        if metadata.get("embed_model") != embed_model:
            raise ModelMismatchError(
                f"{self._collection} was built with {metadata.get('embed_model')}, not "
                f"{embed_model}. Their vectors can't be mixed; run again with --rebuild."
            )
        if BM25 not in (self._params().sparse_vectors or {}):
            self._add_bm25_vectors()

    def metadata(self) -> dict:
        collection = _retry(lambda: self._client.get_collection(self._collection))
        return collection.config.metadata or {}

    def is_indexed(self) -> bool:
        """True once a first sync has finished, also while a later one is running."""
        return "bm25_avg_len" in self.metadata()

    def index_version(self) -> str | None:
        """Identifies the indexed content. None while a sync is changing it."""
        return self.metadata().get("index_version") or None

    def save_metadata(self, values: dict) -> None:
        """Merge values into the collection's metadata."""
        self._client.update_collection(self._collection, metadata=values)

    def load_all(self) -> dict[str, Chunk]:
        chunks: dict[str, Chunk] = {}
        offset = None
        while True:
            points, offset = self._client.scroll(
                self._collection, limit=1000, offset=offset, with_payload=True
            )
            chunks |= {str(point.id): Chunk.model_validate(point.payload) for point in points}
            if offset is None:
                return chunks

    def insert(
        self, chunks: list[Chunk], dense: list[list[float]], bm25: list[SparseVector]
    ) -> None:
        points = [
            models.PointStruct(
                id=chunk.id,
                vector={DENSE: dense_vector, BM25: _to_qdrant(bm25_vector)},
                payload=chunk.model_dump(),
            )
            for chunk, dense_vector, bm25_vector in zip(chunks, dense, bm25, strict=True)
        ]
        self._client.upsert(self._collection, points, wait=True)

    def update_metadata(self, chunks: list[Chunk]) -> None:
        """Rewrite payloads and leave the vectors alone."""
        for batch in batched(chunks, WRITE_BATCH):
            operations = [
                models.OverwritePayloadOperation(
                    overwrite_payload=models.SetPayload(
                        payload=chunk.model_dump(), points=[chunk.id]
                    )
                )
                for chunk in batch
            ]
            self._client.batch_update_points(self._collection, operations, wait=True)

    def update_bm25(self, vectors: dict[str, SparseVector]) -> None:
        """Replace BM25 vectors and leave the dense vectors and payloads alone."""
        for batch in batched(vectors.items(), WRITE_BATCH):
            points = [
                models.PointVectors(id=id_, vector={BM25: _to_qdrant(vector)})
                for id_, vector in batch
            ]
            self._client.update_vectors(self._collection, points, wait=True)

    def search_dense(self, vector: list[float], limit: int) -> list[ScoredChunk]:
        return self._search(vector, DENSE, limit)

    def search_bm25(self, vector: SparseVector, limit: int) -> list[ScoredChunk]:
        # A query made only of stopwords has no terms left.
        return self._search(_to_qdrant(vector), BM25, limit) if vector.indices else []

    def _search(
        self, query: list[float] | models.SparseVector, using: str, limit: int
    ) -> list[ScoredChunk]:
        response = _retry(
            lambda: self._client.query_points(
                self._collection, query=query, using=using, limit=limit, with_payload=True
            )
        )
        return [
            ScoredChunk(Chunk.model_validate(point.payload), point.score)
            for point in response.points
        ]

    def _params(self) -> models.CollectionParams:
        return self._client.get_collection(self._collection).config.params

    def _add_bm25_vectors(self) -> None:
        """Upgrade an index made before BM25 was added. The next sync fills the vectors in."""
        config = models.SparseVectorNameConfig(
            sparse=models.SparseVectorConfig(modifier=models.Modifier.IDF)
        )
        self._client.create_vector_name(self._collection, BM25, config)

    def delete(self, ids: list[str]) -> None:
        for batch in batched(ids, WRITE_BATCH):
            self._client.delete(
                self._collection, models.PointIdsList(points=list(batch)), wait=True
            )

    def count(self) -> int:
        return self._client.count(self._collection, exact=True).count


def _to_qdrant(vector: SparseVector) -> models.SparseVector:
    return models.SparseVector(indices=vector.indices, values=vector.values)
