"""Cut a range of lines into pieces that fit a token budget.

Used directly for languages without a parser, and by the Markdown and Python chunkers for
sections and functions that are too long to stay whole.
"""

from repolens.ingest.tokens import TokenCounter
from repolens.models import Piece

OVERLAP_TOKENS = 40


def split_range(
    lines: list[str],
    first: int,
    last: int,
    budget: int,
    counter: TokenCounter,
    overlap: int = 0,
) -> list[Piece]:
    """Split lines first..last (1-based, inclusive) into pieces of at most `budget` tokens."""
    counts = counter.count_each(lines[first - 1 : last])
    pieces: list[Piece] = []
    start = first
    while start <= last:
        if counts[start - first] > budget:
            parts = counter.split(lines[start - 1], budget)
            pieces += [Piece(start, start, part) for part in parts]
            start += 1
            continue
        end = _furthest_line(counts, start - first, budget) + first
        if end < last:
            end = _best_cut(lines, start, end)
        piece = _trimmed_piece(lines, start, end)
        if piece:
            pieces.append(piece)
        if end < last:
            # The repeated lines must leave room for at least one new line.
            room = budget - counts[end + 1 - first]
            start = _step_back(counts, start, end, first, min(overlap, room))
        else:
            start = end + 1
    return pieces


def chunk_windows(text: str, budget: int, counter: TokenCounter) -> list[Piece]:
    lines = text.split("\n")
    return split_range(lines, 1, len(lines), budget, counter, overlap=OVERLAP_TOKENS)


def _furthest_line(counts: list[int], start: int, budget: int) -> int:
    """Index of the last line that still fits when starting from `start`."""
    used = counts[start]
    end = start
    while end + 1 < len(counts) and used + counts[end + 1] <= budget:
        end += 1
        used += counts[end]
    return end


def _best_cut(lines: list[str], start: int, end: int) -> int:
    """Move the cut back, within the second half, to the most natural boundary.

    A good boundary is one where the next line has little indentation (the end of a block) and
    follows a blank line (the end of a paragraph). Ties go to the longest piece.
    """

    def cost(cut: int) -> tuple[float, bool]:
        next_line = lines[cut]
        if not next_line.strip():
            return (float("inf"), True)
        indent = len(next_line) - len(next_line.lstrip())
        return (indent, bool(lines[cut - 1].strip()))

    candidates = range(end, start + (end - start) // 2 - 1, -1)
    return min(candidates, key=cost)


def _step_back(counts: list[int], start: int, end: int, first: int, overlap: int) -> int:
    """First line of the next piece: repeat up to `overlap` tokens, but always move forward."""
    following = end + 1
    used = 0
    while following - 1 > start and used + counts[following - 1 - first] <= overlap:
        following -= 1
        used += counts[following - first]
    return following


def _trimmed_piece(lines: list[str], start: int, end: int) -> Piece | None:
    """Drop blank lines at both ends so citations point at real content."""
    while start <= end and not lines[start - 1].strip():
        start += 1
    while end >= start and not lines[end - 1].strip():
        end -= 1
    if start > end:
        return None
    return Piece(start, end, "\n".join(lines[start - 1 : end]))
