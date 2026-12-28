"""Check citations in code, and turn them into GitHub permalinks."""

import re
from urllib.parse import quote

from repolens.models import Chunk

MARKER = re.compile(r"\[\s*c\d+(?:\s*,\s*c\d+)*\s*\]")
# The start of a marker at the end of the text, such as "[", "[c1" or "[c1, c".
UNFINISHED_MARKER = re.compile(r"\[\s*(?:c\d+\s*,\s*)*(?:c\d*\s*)?$")


class CitationFilter:
    """Removes citations of unknown sources from a stream of text.

    A marker can arrive split over several pieces, so an unfinished one is held back until the
    rest is known. Users therefore never see a citation that hasn't been checked.
    """

    def __init__(self, known_ids: set[str]):
        self._known = known_ids
        self._held = ""
        self.cited: list[str] = []
        self.invalid: list[str] = []

    def feed(self, text: str) -> str:
        text = self._held + text
        unfinished = UNFINISHED_MARKER.search(text)
        cut = unfinished.start() if unfinished else len(text)
        self._held = text[cut:]
        return MARKER.sub(self._check, text[:cut])

    def finish(self) -> str:
        """Return what was held back; it turned out not to be a citation."""
        held, self._held = self._held, ""
        return held

    def _check(self, marker: re.Match[str]) -> str:
        ids = re.findall(r"c\d+", marker[0])
        for id_ in ids:
            seen = self.cited if id_ in self._known else self.invalid
            if id_ not in seen:
                seen.append(id_)
        return "".join(f"[{id_}]" for id_ in ids if id_ in self._known)


def strip_markers(text: str) -> str:
    return MARKER.sub("", text)


def permalink(chunk: Chunk) -> str:
    # GitHub only links to lines of a Markdown file in its plain view.
    plain = "?plain=1" if chunk.path.lower().endswith((".md", ".markdown", ".mdx")) else ""
    lines = f"#L{chunk.start_line}-L{chunk.end_line}"
    return (
        f"https://github.com/{chunk.repo}/blob/{chunk.commit_sha}/{quote(chunk.path)}{plain}{lines}"
    )
