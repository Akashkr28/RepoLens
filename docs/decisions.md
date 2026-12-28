# Decisions

Each entry gives the choice, the alternative and the trade-off.

## Phase 1: Ingestion

### 1. Read files from git's object store, without a checkout
- **Choice:** fetch one commit into a bare repo and read files with `git cat-file`.
- **Alternative:** a normal clone, then walk the folder.
- **Trade-off:** a little more parsing code. In return, hooks, symlinks, submodules and LFS filters
  from an untrusted repo never get a chance to act.

### 2. Chunk limit of 400 tokens, not 512
- **Choice:** 400 tokens, including the header and the model's special tokens.
- **Alternative:** fill BGE's whole 512-token window.
- **Trade-off:** more chunks. But the reranker reads query and chunk together in 512 tokens, so a
  full-size chunk would lose its end there.

### 3. Structure first, line windows second
- **Choice:** Markdown splits at headings and Python at functions, methods and classes. Line windows
  handle anything too long, unparseable or in another language.
- **Alternative:** fixed-size windows for everything.
- **Trade-off:** chunk sizes vary, and some are very small. Each chunk is about one thing, and has a
  symbol or heading to cite.

### 4. Embed a header with each chunk
- **Choice:** prefix the path and the symbol or heading path, and store the header separately.
- **Alternative:** embed only the raw text.
- **Trade-off:** costs some of the token budget, and renaming a file re-embeds its chunks. A method
  body cut out of its class would otherwise not say where it belongs.

### 5. Chunk ID comes from content, not position
- **Choice:** the ID is a hash of header and text, plus a counter for exact duplicates in one file.
- **Alternative:** path plus line numbers.
- **Trade-off:** line numbers and commit SHA need a separate metadata update when code moves. That is
  cheap, while path plus line numbers would re-embed a whole file after one inserted line.

### 6. Qdrant is the only record of what is indexed
- **Choice:** compare new chunks with the IDs already in Qdrant.
- **Alternative:** a manifest file or table next to it.
- **Trade-off:** each run reads all stored payloads. There is no second record to drift out of sync.

### 7. Insert, then update, then delete
- **Choice:** stale chunks are deleted last, and embeddings are written in batches.
- **Alternative:** delete first, or rebuild every time.
- **Trade-off:** old and new chunks coexist briefly during a run. A crash leaves extra chunks, never
  missing ones, and the next run resumes.

### 8. Only a model change needs `--rebuild`
- **Choice:** the collection stores the embedding model and revision, and refuses to mix models.
- **Alternative:** also store a chunker version, as first planned.
- **Trade-off:** none found. A chunker change produces different content hashes, so the normal
  comparison already replaces exactly the affected chunks.

### 9. FastAPI corpus: docs, package and doc examples only
- **Choice:** index `docs/en/docs`, `fastapi` and `docs_src`. Leave out release notes, tests and
  translations.
- **Alternative:** index the whole repo.
- **Trade-off:** questions about version history or the test suite can't be answered. Tests hold about
  four times as many lines as the package, largely OpenAPI snapshots.

### 10. GitHub repos only
- **Choice:** accept only `https://github.com/<owner>/<repo>`.
- **Alternative:** any git URL.
- **Trade-off:** no GitLab or Bitbucket. Citations are GitHub permalinks, and one strict URL pattern
  rules out git's riskier transports.
