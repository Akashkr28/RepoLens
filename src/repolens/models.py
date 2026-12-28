"""Data passed between the ingestion steps."""

import hashlib
import uuid
from dataclasses import dataclass

from pydantic import BaseModel


@dataclass(frozen=True)
class SourceFile:
    path: str
    text: str


@dataclass(frozen=True)
class Piece:
    """A run of source lines (1-based, inclusive) produced by a chunker."""

    start_line: int
    end_line: int
    text: str
    symbol: str | None = None
    heading_path: tuple[str, ...] = ()


class Chunk(BaseModel):
    """What is stored in Qdrant for each point."""

    repo: str
    commit_sha: str
    path: str
    start_line: int
    end_line: int
    symbol: str | None
    heading_path: list[str]
    content_hash: str
    header: str
    text: str
    # Tells apart identical chunks in one file, which share a content hash.
    occurrence: int = 0

    @property
    def embed_text(self) -> str:
        return f"{self.header}\n{self.text}"

    @property
    def id(self) -> str:
        """Depends on content, not position, so moved code keeps its ID and its vector."""
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.content_hash}:{self.occurrence}"))


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    score: float


def hash_content(embed_text: str) -> str:
    return hashlib.sha256(embed_text.encode()).hexdigest()
