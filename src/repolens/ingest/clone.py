"""Fetch one commit and read its files straight from git's object store.

The repo is never checked out. No file from it is written to disk under its own name, so
hooks, symlinks, submodules and LFS filters have nothing to act on.
"""

import os
import re
import subprocess
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

GITHUB_URL = re.compile(r"https://github\.com/([\w-][\w.-]*)/([\w.-]+?)(?:\.git)?/?")
FULL_SHA = re.compile(r"[0-9a-f]{40}")


class GitError(RuntimeError):
    pass


@dataclass(frozen=True)
class TreeEntry:
    path: str
    mode: str
    blob_sha: str
    size: int


def parse_github_url(url: str) -> str:
    """Return "owner/name". Only GitHub is accepted because citations are GitHub permalinks."""
    match = GITHUB_URL.fullmatch(url)
    if not match:
        raise ValueError(f"Expected https://github.com/<owner>/<repo>, got {url!r}")
    return f"{match[1]}/{match[2]}"


def run_git(*args: str, protocol: str = "https", stdin: bytes | None = None) -> bytes:
    env = os.environ | {"GIT_TERMINAL_PROMPT": "0", "GIT_ALLOW_PROTOCOL": protocol}
    result = subprocess.run(["git", *args], input=stdin, capture_output=True, env=env, timeout=600)
    if result.returncode != 0:
        raise GitError(f"git {args[0]} failed: {result.stderr.decode(errors='replace').strip()}")
    return result.stdout


def resolve_ref(url: str, ref: str, protocol: str = "https") -> str:
    """Turn a branch, tag or HEAD into a full commit SHA."""
    if FULL_SHA.fullmatch(ref):
        return ref
    if ref.startswith("-"):
        raise ValueError(f"Invalid ref {ref!r}")
    names = ["HEAD"] if ref == "HEAD" else [f"refs/tags/{ref}", f"refs/heads/{ref}"]
    output = run_git("ls-remote", url, *names, f"refs/tags/{ref}^{{}}", protocol=protocol).decode()
    found = {name: sha for sha, name in (line.split("\t") for line in output.splitlines())}
    # An annotated tag has its own SHA; the "^{}" entry is the commit it points to.
    for name in [f"refs/tags/{ref}^{{}}", *names]:
        if name in found:
            return found[name]
    raise ValueError(f"No branch or tag named {ref!r}. Short SHAs are not supported.")


def fetch_commit(url: str, sha: str, git_dir: Path, protocol: str = "https") -> None:
    """Download a single commit into a bare repo. Does nothing if it is already there."""
    if not git_dir.exists():
        run_git("init", "--quiet", "--bare", str(git_dir))
    try:
        run_git("--git-dir", str(git_dir), "cat-file", "-e", f"{sha}^{{tree}}")
        return
    except GitError:
        pass
    fetch = ["fetch", "--quiet", "--depth", "1", "--no-tags", "--no-recurse-submodules"]
    run_git("--git-dir", str(git_dir), *fetch, url, sha, protocol=protocol)


def list_tree(git_dir: Path, sha: str) -> list[TreeEntry]:
    output = run_git("--git-dir", str(git_dir), "ls-tree", "-r", "-l", "-z", sha)
    entries = []
    for record in output.decode(errors="replace").split("\0")[:-1]:
        info, path = record.split("\t", 1)
        mode, _, blob_sha, size = info.split()
        entries.append(TreeEntry(path, mode, blob_sha, 0 if size == "-" else int(size)))
    return entries


def read_blobs(git_dir: Path, entries: Iterable[TreeEntry]) -> Iterator[tuple[TreeEntry, bytes]]:
    """Read many files with one git process. Each reply is "<sha> <type> <size>\\n<bytes>\\n"."""
    entries = list(entries)
    request = "".join(f"{entry.blob_sha}\n" for entry in entries).encode()
    output = run_git("--git-dir", str(git_dir), "cat-file", "--batch", stdin=request)
    position = 0
    for entry in entries:
        header_end = output.index(b"\n", position)
        size = int(output[position:header_end].split()[2])
        start = header_end + 1
        yield entry, output[start : start + size]
        position = start + size + 1
