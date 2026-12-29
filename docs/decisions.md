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

## Phase 2: Hybrid retrieval

### 11. BM25 weights computed by us, IDF by Qdrant
- **Choice:** store each term's length-normalised weight as a sparse vector, and use Qdrant's IDF
  modifier at query time.
- **Alternative:** Qdrant's built-in BM25 model, or a separate search engine.
- **Trade-off:** we own the formula and must test it. In return we control the tokenizer, and IDF
  stays correct as chunks change. An integration test checks scores against a textbook BM25.

### 12. Identifiers are indexed whole and in parts
- **Choice:** `HTTPException` yields `httpexception`, `http` and `exception`. Dotted paths also keep
  the full path as a term.
- **Alternative:** keep only whole names, or only parts.
- **Trade-off:** longer term lists. Exact names score highest, and "response model" still finds
  `response_model`. There is no stemming, so "dependency" doesn't match "dependencies" in BM25; dense
  search has to cover that.

### 13. Average chunk length is frozen until it drifts 10%
- **Choice:** save the average with the index, and rewrite all BM25 vectors only past that drift.
- **Alternative:** recompute after every change.
- **Trade-off:** scores can be slightly off between rewrites. Otherwise any edit would rewrite the
  whole index, because every BM25 weight depends on the average.

### 14. Terms are hashed to 32-bit numbers
- **Choice:** hash each term to its sparse vector index.
- **Alternative:** store a vocabulary that maps terms to numbers.
- **Trade-off:** two terms could in theory collide. There is no vocabulary to keep in sync.

### 15. Fuse by rank, not by score
- **Choice:** Reciprocal Rank Fusion with k=60, written by us.
- **Alternative:** a weighted sum of normalised scores.
- **Trade-off:** RRF ignores how far apart two scores are. But cosine and BM25 scores are on
  different scales, and a weighted sum would need tuning.

### 16. The two searches overlap by using a thread
- **Choice:** BM25 runs on a worker thread while the caller embeds the query and searches dense.
- **Alternative:** async code throughout.
- **Trade-off:** the pool size caps parallel BM25 searches. Embedding and reranking are CPU-bound, so
  they would need threads under async anyway.

### 17. Query instruction for BGE
- **Choice:** prefix queries, not documents, with the instruction from the model card.
- **Alternative:** no instruction, which the card says costs v1.5 only a little quality.
- **Trade-off:** a few more tokens per query. To be checked on the dev set in Phase 4.

## Phase 3: Answers with citations

### 18. Our own citation markers, not Anthropic's citations feature
- **Choice:** the model writes `[c3]`, and code checks each ID against the retrieved chunks.
- **Alternative:** the API's built-in citations, which return the quoted text.
- **Trade-off:** we depend on the model following a format. In return the check is ours, works with
  any model, and maps directly to a file and line range. It proves that a cited source was
  retrieved, not that it supports the claim; the Phase 4 faithfulness score covers that.

### 19. Citations are checked while streaming
- **Choice:** hold back text that could be the start of a marker until it is complete and checked.
- **Alternative:** check after generation and send a corrected answer.
- **Trade-off:** a few characters arrive slightly late. Users never see an invalid citation.

### 20. Two ways to refuse
- **Choice:** refuse before calling the model if the best reranker score is below a threshold. Above
  it, the prompt tells the model to refuse when the sources don't hold the answer.
- **Alternative:** only one of the two.
- **Trade-off:** two paths to test. The score alone can't do it: on 48 trial questions, answerable
  and unanswerable scores overlapped. The threshold is therefore low, to avoid wrong refusals.

### 21. Provisional threshold of -3
- **Choice:** -3 refused 0 of 23 answerable and 11 of 25 unanswerable trial questions.
- **Alternative:** 0 would refuse 17 unanswerable ones, but also 2 answerable ones.
- **Trade-off:** more questions reach the model and cost money. The trial questions in
  `evals/datasets/threshold_probe.jsonl` were drafted by Claude and are not the golden dataset. The
  value must be tuned again on the Phase 4 development split.

### 22. Defences against prompt injection
- **Choice:** retrieved text goes only in the user message, inside a tag with a random name. The
  system prompt calls it data. The model has no tools, and code checks its citations.
- **Alternative:** escape or filter suspicious text.
- **Trade-off:** none of this forces a model to ignore planted text, so a wrong answer is still
  possible. The damage is limited to that answer. Escaping would change the code being quoted.

### 23. A failed rewrite falls back to the original question
- **Choice:** search with the user's own words if rewriting fails or returns something unusable.
- **Alternative:** return an error.
- **Trade-off:** a follow-up may retrieve worse sources, but still gets an answer.

### 24. Low effort for answers
- **Choice:** `low` effort, set in the config.
- **Alternative:** the model's default, `medium`.
- **Trade-off:** possibly less thorough answers. Sonnet 5.6 always thinks before it writes, which
  delays the first token. To be compared on the development split in Phase 4.

### 25. No fallback model
- **Choice:** if the model declines a question, report an error.
- **Alternative:** the API's server-side fallback, which retries on another model.
- **Trade-off:** a rare declined question gets no answer. Every eval score belongs to exactly one
  model.

### 26. The API key must be set explicitly
- **Choice:** without `ANTHROPIC_API_KEY`, answering fails with a clear message.
- **Alternative:** let the SDK look for other credentials on the machine.
- **Trade-off:** one more setup step. It can't silently bill an account that wasn't meant for this.

### 27. Gemini as a second provider, for development
- **Choice:** one more class behind the same `LLM` interface, selected by `REPOLENS_LLM_PROVIDER`.
  Claude stays the default. It uses Google's Interactions API with `store=False`, because
  `generate_content` is now marked as legacy.
- **Alternative:** wait for a Claude key, or use a library that wraps many providers.
- **Trade-off:** a second SDK to maintain, and it exports the errors we need only from a private
  module. The free tier also lets Google use the data, so it is not for private repos. Each answer's
  metrics name the model, and final eval scores must all come from one model.

## Phase 4: Evals

### 28. A match means overlapping lines, not the same chunk
- **Choice:** the dataset stores file and line ranges. A chunk matches if at least half of the
  shorter range overlaps.
- **Alternative:** store the expected chunk IDs.
- **Trade-off:** the 50% rule is a judgement call. In return, the dataset survives changes to the
  chunker, so chunking strategies can be compared.

### 29. Multi-part evidence and alternatives
- **Choice:** a question can need several ranges, and each range can list alternatives that are just
  as good.
- **Alternative:** one range per question.
- **Trade-off:** more to review. Alternatives were added after seeing correct chunks counted as
  misses. Any passage we haven't listed still counts as a miss, so recall is understated.

### 30. nDCG counts each piece of evidence once
- **Choice:** a chunk gains only if it finds evidence that no earlier chunk found.
- **Alternative:** count every matching chunk.
- **Trade-off:** differs from the simplest textbook form. Otherwise a long function split into three
  chunks would score three times.

### 31. The test split is locked in code
- **Choice:** test scores can't be computed until every test question is marked as verified. Reports
  on unverified questions carry a "Draft" banner.
- **Alternative:** rely on discipline.
- **Trade-off:** no early look at test numbers, which is the point.

### 32. The judge is a different, stronger model
- **Choice:** Opus judges Sonnet, and Gemini Flash judges Flash-Lite. The judge sees a written
  rubric, the sources, the reference answer and a 0 to 2 scale.
- **Alternative:** let the answering model grade itself.
- **Trade-off:** costs more. Models tend to favour their own answers. The judge is itself checked
  against 15 answers scored by a person, who doesn't see the judge's scores first.

### 33. Refusals are scored in code
- **Choice:** refusing an answerable question gives 0 for correctness, without calling the judge.
  Refusal accuracy on unanswerable questions is a separate metric.
- **Alternative:** let the judge score refusals.
- **Trade-off:** none found. It is cheaper and can't vary.

### 34. The CI gate uses the development split
- **Choice:** gate on the 17 answerable development questions. One lost question is 5.9 points, so
  any single loss fails the build.
- **Alternative:** gate on all 50, where one question is 2 points.
- **Trade-off:** a strict and coarse gate. Using test questions would mean changing the code until
  they pass, which is tuning on the test split. Retrieval gives the same result on every run, and
  scored the same on a Mac and in a Linux container, so strictness doesn't cause random failures.

### 35. Model replies are cached in SQLite
- **Choice:** store each answer and verdict under a hash of everything that can affect it.
- **Alternative:** repeat all calls on every run.
- **Trade-off:** a cached reply hides the randomness between runs. In return, a run stopped by a
  quota resumes, and nothing is paid for twice.

### 36. Retrieval settings unchanged after the development runs
- **Choice:** keep hybrid search with plain reranking, and the evidence threshold of -3.
- **Alternative:** switch to one of the variants tried on the development split. The best, fusing the
  reranker's order with the hybrid order, found all evidence for 14 of 17 questions instead of 11.
- **Trade-off:** may leave quality unused. But seven variants were tried on 17 unreviewed questions,
  so a gap of three can be luck. The reranker does push down code chunks, which fits its training on
  web passages. To be settled once the questions are verified.

### 37. A refusal can come first or last
- **Choice:** an answer counts as a refusal if it starts or ends with the refusal sentence.
- **Alternative:** only accept the sentence on its own, as the prompt demands.
- **Trade-off:** an answer that is partly useful but ends with the sentence loses its citations. The
  first development run had a refusal that explained itself first and was counted as an answer.

## Phase 5: Latency, cost and observability

### 38. Rerank in batches of 4
- **Choice:** score 4 chunks at a time.
- **Alternatives:** the library's default of 32, ONNX, or a quantised model.
- **Trade-off:** none found on CPU. Texts in a batch are padded to the longest one, so one batch of 30
  wastes work on short chunks. In a trial on 20 queries the median fell from 627 to 392 ms with
  identical scores. ONNX was slower on the M1 (865 ms), and the quantised model changed the order of
  the top 6 for 11 of 20 queries.

### 39. Two caches with different keys
- **Choice:** retrieval results are keyed by query, mode, settings and index version. Embeddings are
  keyed by query and model only.
- **Alternative:** put the commit SHA in both keys.
- **Trade-off:** embeddings differ slightly from the brief, which asked for the SHA in both. A query's
  embedding doesn't depend on the indexed commit, so it stays usable after re-indexing.

### 40. The cache key holds the index version, so nothing is invalidated
- **Choice:** each sync saves a version made of the commit SHA and a hash of the chunks. It is blank
  while a sync runs, which turns caching off.
- **Alternative:** a time limit, or clearing the cache after each sync.
- **Trade-off:** reads the version from Qdrant on every request, which takes a few milliseconds. A
  stale result is never served, even if another process updates the index.

### 41. Caches live in memory
- **Choice:** a small least-recently-used cache inside the server.
- **Alternative:** Redis.
- **Trade-off:** lost on restart, not shared between servers, and two identical questions at the same
  moment both do the work. One service less to run.

### 42. Traces don't hold the question
- **Choice:** store timings, tokens, cost and chunk IDs only.
- **Alternative:** store the question too, which would make debugging easier.
- **Trade-off:** a bad answer can't be replayed from its trace. Questions can contain private code.

### 43. Unknown costs are stored as unknown
- **Choice:** if a model has no price, or a reply is cut off, the cost is empty rather than 0.
- **Alternative:** count it as 0.
- **Trade-off:** totals can be too low, but /stats says how many requests are missing from them.

### 44. Percentiles from SQLite, trends from Prometheus
- **Choice:** /stats computes exact nearest-rank percentiles from the latest traces. /metrics exposes
  histograms.
- **Alternative:** only one of them.
- **Trade-off:** two outputs for the same data. Prometheus histograms only estimate percentiles from
  buckets, while /stats has no history over time.

### 45. Reuse connections to Qdrant, also on localhost
- **Choice:** turn connection reuse on.
- **Alternative:** the client library's default, which turns it off for localhost.
- **Trade-off:** none found. With the default, 34 of 12,000 searches failed in a stress test with 20
  threads. With reuse none did, and it ran about 6 times faster. The first benchmark exposed this.

### 46. The benchmark runs inside one process
- **Choice:** call the pipeline directly, with a stand-in for the LLM unless real calls are confirmed.
- **Alternative:** a load generator against the HTTP server.
- **Trade-off:** leaves out HTTP overhead. Retrieval can be measured for free, and caches can be
  cleared between rounds. The report is marked as not quotable if the machine was already busy.

## Phase 6: Web interface

### 47. Read the event stream by hand
- **Choice:** `fetch` plus a small parser of our own for server-sent events.
- **Alternative:** the browser's `EventSource`.
- **Trade-off:** about 40 lines to test. `EventSource` can only send GET requests, and the question
  and history belong in a POST body, not in a URL that ends up in logs.

### 48. Model output is never trusted in the page
- **Choice:** answers are shown as Markdown without images, links or HTML. Only citations that the
  server has checked become clickable.
- **Alternative:** render everything the model writes.
- **Trade-off:** a useful link in an answer isn't clickable. Otherwise a planted instruction could
  make the model write an image address that leaks data as soon as the browser loads it.

### 49. Source files are read from git, at the indexed commit
- **Choice:** the side panel loads the file from the local bare clone and marks the cited lines.
- **Alternative:** show only the stored chunk, or fetch the file from GitHub.
- **Trade-off:** the server needs the clone. If it is missing, the panel shows the stored chunk. Paths
  are looked up inside the commit, so they can't reach other files on the server.

### 50. No router, state library or chart library
- **Choice:** three screens switched by the URL hash, React state, and a chart drawn as SVG.
- **Alternative:** the usual libraries for each.
- **Trade-off:** more of our own code as the app grows. For now there are three runtime
  dependencies, and every part can be explained.

### 51. Latency chart on a log scale, with the numbers beside it
- **Choice:** dots for p50, p95 and p99 on a logarithmic axis, in a table that also prints the values.
- **Alternative:** bars on a linear axis.
- **Trade-off:** distances on a log axis are easy to misread. But stages range from under 1 ms to
  many seconds, and on a linear axis most of them would be invisible.

### 52. Vite 6 and port 8010
- **Choice:** Vite 6 with Vitest 4 and happy-dom. The API moved from port 8000 to 8010.
- **Alternative:** the newest Vite, which needs Node 22.12 or later.
- **Trade-off:** one major version behind. It runs on the installed Node 22.11 and has no known
  vulnerabilities. Port 8000 is a common default and was already taken on the development machine.

## Phase 7: Hardening and deployment

### 53. Reserve the highest possible cost before each call
- **Choice:** book the worst case first, then replace it with the real cost.
- **Alternative:** add up costs afterwards and stop once the cap is passed.
- **Trade-off:** the last part of the cap can go unused. Counting afterwards would let many
  simultaneous requests overshoot it. If a call may have been billed but its cost is unknown, the full
  reservation stays.

### 54. Fall back without the reranker, but never in evals
- **Choice:** if reranking fails, the server uses the fused results and says so in the response, the
  logs and a counter. In the evals the same failure is an error.
- **Alternative:** fail the request, or fall back everywhere.
- **Trade-off:** some answers are based on a different ranking. In an eval, a silent fallback would
  give scores for the wrong pipeline. Degraded results aren't cached.

### 55. Retry reads, not writes
- **Choice:** searches are tried up to three times with growing, slightly random waits, and only after
  temporary errors. LLM calls use the retries of the SDKs.
- **Alternative:** retry everything.
- **Trade-off:** a failed ingestion stops, but running it again continues where it left off.

### 56. Time limit on silence, not on the whole answer
- **Choice:** give up when the model sends nothing for 60 seconds.
- **Alternative:** one limit for the complete answer.
- **Trade-off:** a slow but steady answer can take long; the token limit bounds it. Long answers
  aren't cut off while they are still being written.

### 57. Limits in memory, per server
- **Choice:** a sliding window per client address, plus a cap on requests running at once.
- **Alternative:** Redis, or limits in the proxy.
- **Trade-off:** counts restart with the server, and several servers would each count alone. The cap
  on running requests matters most: reranking uses the whole CPU, so queueing helps nobody.

### 58. /health checks nothing, /ready checks everything
- **Choice:** /health only shows that the process answers. /ready also checks the index and the key.
- **Alternative:** one endpoint.
- **Trade-off:** two endpoints to explain. If /health depended on Qdrant, an outage there would make
  Docker restart a healthy app.

### 59. One image for the API and the web app
- **Choice:** FastAPI serves the built frontend, and the models are inside the image.
- **Alternative:** nginx as a second container, and a model download at the first start.
- **Trade-off:** an image of 2.7 GB. One container less, and starting doesn't depend on Hugging Face.

### 60. Caddy in front of a public server
- **Choice:** Caddy handles HTTPS and passes on the visitor's address. The app itself is only
  reachable from the server.
- **Alternative:** open the app's port directly.
- **Trade-off:** one more container. The rate limit needs the real address, and Caddy replaces a
  forged X-Forwarded-For header, which was tested.
