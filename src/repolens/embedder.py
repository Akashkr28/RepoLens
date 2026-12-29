"""Local BGE embeddings."""

from typing import Protocol

from sentence_transformers import SentenceTransformer

from repolens.ingest.tokens import TokenCounter

# From the model card: for queries only, never for documents.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str
    dimension: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, query: str) -> list[float]: ...


class BgeEmbedder:
    def __init__(self, model: str, revision: str):
        # CPU, because Docker on a Mac has no GPU access and measurements should be comparable.
        self._model = SentenceTransformer(model, revision=revision, device="cpu")
        self.name = f"{model}@{revision}"
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(f"{model} doesn't report its vector size")
        self.dimension: int = dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # The model's own last layer normalises, so dot product equals cosine similarity.
        return self._model.encode(texts, batch_size=32, show_progress_bar=False).tolist()

    def embed_query(self, query: str) -> list[float]:
        return self.embed_documents([QUERY_INSTRUCTION + query])[0]

    def token_counter(self) -> TokenCounter:
        def tokenize(texts: list[str]) -> list[list[tuple[int, int]]]:
            return self._model.tokenizer(
                texts, add_special_tokens=False, return_offsets_mapping=True, verbose=False
            )["offset_mapping"]

        return TokenCounter(tokenize)
