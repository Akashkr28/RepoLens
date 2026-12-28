"""Find functions, classes and module-level code with `ast`. The source is parsed, never run."""

import ast
import warnings
from dataclasses import dataclass

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


@dataclass(frozen=True)
class Region:
    first: int
    last: int
    symbol: str | None


def find_regions(text: str) -> list[Region] | None:
    """Split a module so every line belongs to exactly one region. None if it can't be parsed."""
    if "\r" in text:
        # Python ends a line at a lone "\r" but GitHub does not, so line numbers would differ.
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    lines = text.split("\n")
    return _split_body(tree.body, 1, len(lines), None, lines)


def _split_body(
    body: list[ast.stmt], first: int, last: int, owner: str | None, lines: list[str]
) -> list[Region]:
    """Give each function its own region; what lies between them belongs to `owner`."""
    regions: list[Region] = []
    cursor = first
    for node in body:
        if not isinstance(node, FunctionNode | ast.ClassDef):
            continue
        start = _start_with_decorators_and_comments(node, cursor, lines)
        end = node.end_lineno or node.lineno
        if start > cursor:
            regions.append(Region(cursor, start - 1, owner))
        symbol = f"{owner}.{node.name}" if owner else node.name
        if isinstance(node, ast.ClassDef):
            regions += _split_body(node.body, start, end, symbol, lines)
        else:
            regions.append(Region(start, end, symbol))
        cursor = end + 1
    if cursor <= last:
        regions.append(Region(cursor, last, owner))
    return regions


def _start_with_decorators_and_comments(
    node: FunctionNode | ast.ClassDef, earliest: int, lines: list[str]
) -> int:
    """`node.lineno` is the "def" line, which leaves out decorators and the comment above."""
    start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    while start > earliest and lines[start - 2].lstrip().startswith("#"):
        start -= 1
    return start
