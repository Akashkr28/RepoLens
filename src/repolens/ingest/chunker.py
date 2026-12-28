"""Turn a source file into chunks, choosing the splitter by file type."""

from collections import Counter
from dataclasses import replace
from pathlib import PurePosixPath

from repolens.ingest.markdown import find_sections
from repolens.ingest.python_ast import find_regions
from repolens.ingest.tokens import SPECIAL_TOKENS, TokenCounter
from repolens.ingest.windows import chunk_windows, split_range
from repolens.models import Chunk, Piece, SourceFile, hash_content

MARKDOWN_SUFFIXES = {".md", ".markdown", ".mdx"}
MAX_HEADER_TOKENS = 80


def chunk_file(
    file: SourceFile, repo: str, commit_sha: str, max_tokens: int, counter: TokenCounter
) -> list[Chunk]:
    chunks = []
    seen: Counter[str] = Counter()
    for piece in _split(file, max_tokens, counter):
        header = _header(file.path, piece, counter)
        content_hash = hash_content(f"{header}\n{piece.text}")
        chunks.append(
            Chunk(
                repo=repo,
                commit_sha=commit_sha,
                path=file.path,
                start_line=piece.start_line,
                end_line=piece.end_line,
                symbol=piece.symbol,
                heading_path=list(piece.heading_path),
                content_hash=content_hash,
                header=header,
                text=piece.text,
                occurrence=seen[content_hash],
            )
        )
        seen[content_hash] += 1
    return chunks


def _split(file: SourceFile, max_tokens: int, counter: TokenCounter) -> list[Piece]:
    suffix = PurePosixPath(file.path).suffix.lower()
    lines = file.text.split("\n")

    if suffix in MARKDOWN_SUFFIXES:
        outlines = [
            Piece(s.first, s.last, "", heading_path=s.heading_path) for s in find_sections(lines)
        ]
    elif suffix == ".py" and (regions := find_regions(file.text)) is not None:
        outlines = [Piece(r.first, r.last, "", symbol=r.symbol) for r in regions]
    else:
        budget = _budget(file.path, Piece(1, 1, ""), max_tokens, counter)
        return chunk_windows(file.text, budget, counter)

    pieces = []
    for outline in outlines:
        budget = _budget(file.path, outline, max_tokens, counter)
        for part in split_range(lines, outline.start_line, outline.end_line, budget, counter):
            pieces.append(replace(part, symbol=outline.symbol, heading_path=outline.heading_path))
    return pieces


def _budget(path: str, piece: Piece, max_tokens: int, counter: TokenCounter) -> int:
    return max_tokens - SPECIAL_TOKENS - counter.count(_header(path, piece, counter))


def _header(path: str, piece: Piece, counter: TokenCounter) -> str:
    """Context a chunk loses when cut out of its file. It is embedded along with the text."""
    header = f"File: {path}"
    if piece.symbol:
        header += f" | Symbol: {piece.symbol}"
    if piece.heading_path:
        header += f" | Section: {' > '.join(piece.heading_path)}"
    return counter.split(header, MAX_HEADER_TOKENS)[0]
