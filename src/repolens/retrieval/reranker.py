"""Local cross-encoder: reads query and chunk together, slower but more accurate."""

from typing import Protocol

from sentence_transformers import CrossEncoder

# Every text in a batch is padded to the longest one, and the model library sorts texts by length.
# Small batches therefore waste less work. Going from 32 to 4 cut the time by over a third.
BATCH_SIZE = 4


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str, revision: str):
        self.name = f"{model}@{revision}"
        self._model = CrossEncoder(model, revision=revision, device="cpu")

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return raw relevance scores. Higher is better; they are not probabilities."""
        pairs = [(query, text) for text in texts]
        return self._model.predict(pairs, batch_size=BATCH_SIZE, show_progress_bar=False).tolist()


class MissingReranker:
    """Stands in for a model that couldn't be loaded, so that the server can start without it."""

    name = "missing"

    def score(self, query: str, texts: list[str]) -> list[float]:
        raise RuntimeError("The reranker model could not be loaded")
