"""Local cross-encoder: reads query and chunk together, slower but more accurate."""

from typing import Protocol

from sentence_transformers import CrossEncoder


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderReranker:
    def __init__(self, model: str, revision: str):
        self._model = CrossEncoder(model, revision=revision, device="cpu")

    def score(self, query: str, texts: list[str]) -> list[float]:
        """Return raw relevance scores. Higher is better; they are not probabilities."""
        pairs = [(query, text) for text in texts]
        return self._model.predict(pairs, show_progress_bar=False).tolist()
