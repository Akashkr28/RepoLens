import subprocess

import pytest

from repolens.config import Corpus
from repolens.ingest.clone import (
    GitError,
    fetch_commit,
    list_tree,
    parse_github_url,
    resolve_ref,
    run_git,
)
from repolens.ingest.pipeline import load_files


def git(repo, *args):
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
    command = ["git", "-C", str(repo), *identity, "-c", "commit.gpgsign=false", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def origin(tmp_path):
    repo = tmp_path / "origin"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "a.py").write_text("x = 1\n")
    (repo / "émoji file.md").write_text("# Hi\nthere\n")
    (repo / "blob.txt").write_bytes(b"\0\1")
    (repo / "link.py").symlink_to("/etc/passwd")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "one")
    git(repo, "tag", "-a", "v1", "-m", "annotated")
    return repo


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/fastapi/fastapi",
        "https://github.com/fastapi/fastapi.git",
        "https://github.com/fastapi/fastapi/",
    ],
)
def test_github_urls(url):
    assert parse_github_url(url) == "fastapi/fastapi"


@pytest.mark.parametrize(
    "url",
    [
        "http://github.com/a/b",
        "https://github.com.evil.com/a/b",
        "https://user:pw@github.com/a/b",
        "https://github.com/a",
        "--upload-pack=touch /tmp/x",
        "ext::sh -c id",
        "/etc",
    ],
)
def test_other_urls_are_rejected(url):
    with pytest.raises(ValueError):
        parse_github_url(url)


def test_fetch_and_load_without_a_checkout(origin, tmp_path):
    sha = resolve_ref(str(origin), "main", protocol="file")
    git_dir = tmp_path / "copy.git"
    fetch_commit(str(origin), sha, git_dir, protocol="file")

    loaded = load_files(git_dir, sha, Corpus(repo="x"), 1000)

    assert {f.path: f.text for f in loaded.files} == {
        "a.py": "x = 1\n",
        "émoji file.md": "# Hi\nthere\n",
    }
    assert loaded.skipped == {"symlink or submodule": 1, "binary or data file": 1}
    assert not (git_dir / "a.py").exists()


def test_annotated_tag_resolves_to_its_commit(origin):
    assert resolve_ref(str(origin), "v1", protocol="file") == git(origin, "rev-parse", "HEAD")


def test_unknown_ref(origin):
    with pytest.raises(ValueError, match="No branch or tag"):
        resolve_ref(str(origin), "nope", protocol="file")


def test_fetching_a_known_commit_does_not_need_the_remote(origin, tmp_path):
    sha = git(origin, "rev-parse", "HEAD")
    git_dir = tmp_path / "copy.git"
    fetch_commit(str(origin), sha, git_dir, protocol="file")
    fetch_commit("/does/not/exist", sha, git_dir, protocol="file")
    assert len(list_tree(git_dir, sha)) == 4


def test_only_https_is_allowed_by_default(origin):
    with pytest.raises(GitError, match="not allowed"):
        run_git("ls-remote", f"file://{origin}")
