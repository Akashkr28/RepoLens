"""Decide which files are worth indexing. Every rule returns the reason for a skip."""

from fnmatch import fnmatchcase
from pathlib import PurePosixPath

from repolens.config import Corpus
from repolens.ingest.clone import TreeEntry

REGULAR_FILE_MODES = {"100644", "100755"}

VENDORED_DIRS = {
    "node_modules", "vendor", "third_party", "site-packages", "bower_components",
    "dist", "build", ".venv", "venv", "__pycache__",
}  # fmt: skip

LOCKFILES = {
    "uv.lock", "poetry.lock", "pdm.lock", "pipfile.lock", "package-lock.json", "yarn.lock",
    "pnpm-lock.yaml", "bun.lock", "cargo.lock", "gemfile.lock", "composer.lock", "go.sum",
}  # fmt: skip

NON_TEXT_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".svg", ".pdf", ".zip", ".gz", ".tar",
    ".whl", ".jar", ".so", ".dll", ".dylib", ".exe", ".bin", ".woff", ".woff2", ".ttf", ".eot",
    ".mp3", ".mp4", ".mov", ".pyc", ".db", ".sqlite", ".parquet", ".csv", ".ipynb",
}  # fmt: skip

GENERATED_SUFFIXES = (".min.js", ".min.css", ".map", "_pb2.py", "_pb2_grpc.py", ".pb.go")
GENERATED_MARKERS = ("@generated", "do not edit")


def skip_by_metadata(entry: TreeEntry, corpus: Corpus, max_bytes: int) -> str | None:
    """Rules that need only the path, mode and size, so skipped files are never read."""
    path = PurePosixPath(entry.path)
    name = path.name.lower()
    if entry.mode not in REGULAR_FILE_MODES:
        return "symlink or submodule"
    if corpus.include and not _matches(entry.path, corpus.include):
        return "not in corpus include list"
    if _matches(entry.path, corpus.exclude):
        return "in corpus exclude list"
    if VENDORED_DIRS & set(path.parts[:-1]):
        return "vendored or build folder"
    if name in LOCKFILES:
        return "lockfile"
    if name.endswith(GENERATED_SUFFIXES):
        return "generated"
    if path.suffix.lower() in NON_TEXT_SUFFIXES:
        return "binary or data file"
    if entry.size > max_bytes:
        return "over size limit"
    return None


def decode_text(data: bytes) -> tuple[str | None, str | None]:
    """Return (text, None) or (None, skip reason)."""
    if b"\0" in data:
        return None, "binary or data file"
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return None, "not UTF-8"
    if not text.strip():
        return None, "empty"
    first_lines = "\n".join(text.split("\n", 5)[:5]).lower()
    if any(marker in first_lines for marker in GENERATED_MARKERS):
        return None, "generated"
    return text.replace("\r\n", "\n"), None


def _matches(path: str, patterns: list[str]) -> bool:
    return any(fnmatchcase(path, pattern) for pattern in patterns)
