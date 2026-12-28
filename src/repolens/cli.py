"""Command line entry point."""

import argparse
import sys
import time
from pathlib import Path

from qdrant_client import QdrantClient

from repolens.config import Corpus, RetrievalMode, Settings, load_corpus
from repolens.embedder import BgeEmbedder
from repolens.ingest.clone import GitError, fetch_commit, parse_github_url, resolve_ref
from repolens.ingest.pipeline import chunk_files, load_files
from repolens.ingest.sync import sync_chunks
from repolens.retrieval.reranker import CrossEncoderReranker
from repolens.retrieval.retriever import Retriever
from repolens.store import ChunkStore, ModelMismatchError, collection_name


def ingest(corpus: Corpus, settings: Settings, rebuild: bool) -> None:
    started = time.perf_counter()
    repo = parse_github_url(corpus.repo)
    sha = resolve_ref(corpus.repo, corpus.sha or "HEAD")
    print(f"Fetching {repo} at {sha}")
    git_dir = settings.data_dir / "repos" / f"{repo.replace('/', '__')}.git"
    git_dir.parent.mkdir(parents=True, exist_ok=True)
    fetch_commit(corpus.repo, sha, git_dir)

    loaded = load_files(git_dir, sha, corpus, settings.max_file_bytes)
    print(f"Files: {len(loaded.files)} to index, {loaded.skipped.total()} skipped")
    for reason, count in loaded.skipped.most_common():
        print(f"  {count:>5}  {reason}")

    embedder = BgeEmbedder(settings.embed_model, settings.embed_revision)
    counter = embedder.token_counter()
    chunks = chunk_files(loaded.files, repo, sha, settings.max_chunk_tokens, counter)
    print(f"Chunks: {len(chunks)}")

    store = ChunkStore(QdrantClient(url=settings.qdrant_url, timeout=60), collection_name(repo))
    store.prepare(embedder.name, embedder.dimension, rebuild)
    result = sync_chunks(
        chunks, store, embedder, lambda done, total: print(f"  embedded {done}/{total}")
    )
    print(
        f"Embedded {result.embedded}, metadata updated {result.metadata_updated}, "
        f"unchanged {result.unchanged}, deleted {result.deleted}, "
        f"BM25 rewritten {result.bm25_rewritten}"
    )
    print(f"Index holds {store.count()} chunks. Took {time.perf_counter() - started:.1f}s")


def search(corpus: Corpus, settings: Settings, query: str, mode: RetrievalMode) -> None:
    store = ChunkStore(
        QdrantClient(url=settings.qdrant_url, timeout=60),
        collection_name(parse_github_url(corpus.repo)),
    )
    retriever = Retriever(
        store,
        BgeEmbedder(settings.embed_model, settings.embed_revision),
        CrossEncoderReranker(settings.rerank_model, settings.rerank_revision)
        if mode is RetrievalMode.HYBRID_RERANK
        else None,
        settings.retrieval_candidates,
        settings.rrf_k,
    )
    for rank, hit in enumerate(retriever.search(query, mode, settings.retrieval_top_k).hits, 1):
        chunk = hit.chunk
        name = chunk.symbol or " > ".join(chunk.heading_path) or "(module level)"
        print(f"{rank}. {hit.score:8.4f}  {chunk.path}:{chunk.start_line}-{chunk.end_line}  {name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="repolens")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("ingest", help="index a GitHub repo at one commit")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("url", nargs="?", help="https://github.com/<owner>/<repo>")
    source.add_argument("--corpus", type=Path, help="TOML file with repo, sha and filters")
    command.add_argument("--ref", help="branch, tag or full SHA (default: corpus SHA or HEAD)")
    command.add_argument("--rebuild", action="store_true", help="delete the index and start over")

    command = commands.add_parser("search", help="show the chunks found for a query")
    command.add_argument("query")
    command.add_argument("--corpus", type=Path, default=Path("corpora/fastapi.toml"))
    command.add_argument("--url", help="search this indexed repo instead of the corpus")
    command.add_argument("--mode", type=RetrievalMode, choices=list(RetrievalMode))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        settings = Settings()
        corpus = Corpus(repo=args.url) if args.url else load_corpus(args.corpus)
        if args.command == "search":
            search(corpus, settings, args.query, args.mode or settings.retrieval_mode)
            return
        if args.ref:
            corpus = corpus.model_copy(update={"sha": args.ref})
        ingest(corpus, settings, args.rebuild)
    except (GitError, ModelMismatchError, OSError, ValueError) as error:
        sys.exit(f"error: {error}")
