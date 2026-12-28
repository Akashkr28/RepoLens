"""Split Markdown at headings and keep the path of headings above each section.

Only "#" headings are recognised, not the older underlined style.
"""

import re
from dataclasses import dataclass

HEADING = re.compile(r" {0,3}(#{1,6})\s+(.*)")
# A backtick fence can't have backticks after it; "```x```" on one line is inline code.
FENCE = re.compile(r"\s*(`{3,}(?=[^`]*$)|~{3,})(.*)")
# MkDocs anchors: "## Install { #install }"
CLOSING_HASHES = re.compile(r"(^|\s+)#+\s*$")
ANCHOR = re.compile(r"\s*\{\s*#[^}]*\}\s*$")


@dataclass(frozen=True)
class Section:
    first: int
    last: int
    heading_path: tuple[str, ...]


def find_sections(lines: list[str]) -> list[Section]:
    """Return sections that contain more than just their heading."""
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    first = 1
    fence: str | None = None

    def close(last: int) -> None:
        body_start = first if stack else first - 1
        if any(line.strip() for line in lines[body_start:last]):
            sections.append(Section(first, last, tuple(title for _, title in stack)))

    for number, line in enumerate(lines, start=1):
        fence, in_code = _update_fence(fence, line)
        heading = None if in_code else HEADING.fullmatch(line)
        if not heading:
            continue
        close(number - 1)
        level = len(heading[1])
        stack = [item for item in stack if item[0] < level]
        stack.append((level, _clean_title(heading[2])))
        first = number
    close(len(lines))
    return sections


def _update_fence(fence: str | None, line: str) -> tuple[str | None, bool]:
    """Track code fences, so "# comment" inside a code block is not taken for a heading."""
    match = FENCE.fullmatch(line)
    if fence is None:
        return (match[1], True) if match else (None, False)
    closes = match and match[1].startswith(fence) and not match[2].strip()
    return (None if closes else fence), True


def _clean_title(title: str) -> str:
    return CLOSING_HASHES.sub("", ANCHOR.sub("", title)).strip()
