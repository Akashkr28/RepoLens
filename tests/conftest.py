import hashlib
import re

import pytest
from qdrant_client import QdrantClient

from repolens.ingest.tokens import TokenCounter
from repolens.store import ChunkStore


def fake_tokenize(texts):
    """One token per word or punctuation mark. Like BERT, it ignores whitespace."""
    return [[m.span() for m in re.finditer(r"\w+|[^\w\s]", text)] for text in texts]


class FakeEmbedder:
    name = "fake@1"
    dimension = 4

    def __init__(self):
        self.embedded = []

    def embed_documents(self, texts):
        self.embedded += texts
        return [[b + 1.0 for b in hashlib.sha256(t.encode()).digest()[:4]] for t in texts]

    def embed_query(self, query):
        return self.embed_documents([query])[0]


@pytest.fixture
def counter():
    return TokenCounter(fake_tokenize)


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def client():
    return QdrantClient(":memory:")


@pytest.fixture
def store(client):
    return ChunkStore(client, "test")
