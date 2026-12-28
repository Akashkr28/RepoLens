"""Everything that talks to Qdrant. One collection per repo."""

from itertools import batched

from qdrant_client import QdrantClient, models

from repolens.models import Chunk

DENSE = "dense"
WRITE_BATCH = 256


class ModelMismatchError(RuntimeError):
    pass


def collection_name(repo: str) -> str:
    return "repolens__" + repo.lower().replace("/", "__")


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
                metadata={"embed_model": embed_model},
            )
            return
        metadata = self._client.get_collection(self._collection).config.metadata or {}
        if metadata.get("embed_model") != embed_model:
            raise ModelMismatchError(
                f"{self._collection} was built with {metadata.get('embed_model')}, not "
                f"{embed_model}. Their vectors can't be mixed; run again with --rebuild."
            )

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

    def insert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        points = [
            models.PointStruct(id=chunk.id, vector={DENSE: vector}, payload=chunk.model_dump())
            for chunk, vector in zip(chunks, vectors, strict=True)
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

    def delete(self, ids: list[str]) -> None:
        for batch in batched(ids, WRITE_BATCH):
            self._client.delete(
                self._collection, models.PointIdsList(points=list(batch)), wait=True
            )

    def count(self) -> int:
        return self._client.count(self._collection, exact=True).count
