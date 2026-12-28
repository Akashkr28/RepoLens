"""Read a commit's files: list, filter, load, chunk."""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from repolens.config import Corpus
from repolens.ingest.chunker import chunk_file
from repolens.ingest.clone import list_tree, read_blobs
from repolens.ingest.filters import decode_text, skip_by_metadata
from repolens.ingest.tokens import TokenCounter
from repolens.models import Chunk, SourceFile


@dataclass(frozen=True)
class LoadedFiles:
    files: list[SourceFile]
    skipped: Counter[str]


def load_files(git_dir: Path, sha: str, corpus: Corpus, max_file_bytes: int) -> LoadedFiles:
    skipped: Counter[str] = Counter()
    accepted = []
    for entry in list_tree(git_dir, sha):
        reason = skip_by_metadata(entry, corpus, max_file_bytes)
        if reason:
            skipped[reason] += 1
        else:
            accepted.append(entry)

    files = []
    for entry, data in read_blobs(git_dir, accepted):
        text, reason = decode_text(data)
        if text is None:
            skipped[reason or "unreadable"] += 1
        else:
            files.append(SourceFile(entry.path, text))
    return LoadedFiles(files, skipped)


def chunk_files(
    files: list[SourceFile], repo: str, sha: str, max_tokens: int, counter: TokenCounter
) -> list[Chunk]:
    return [chunk for file in files for chunk in chunk_file(file, repo, sha, max_tokens, counter)]
