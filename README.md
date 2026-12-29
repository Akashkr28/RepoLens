# RepoLens

Ask questions about a codebase and its docs, and get answers whose citations you can check. Each one
links to the exact lines at the exact commit.

![An answer with its cited lines highlighted](docs/images/ask.jpg)

## The problem

Language models answer questions about code fluently, even when they are wrong or describe an older
version. A plausible answer without evidence costs more time than it saves. RepoLens is built around
three rules:

- **Every citation is checked in code.** The model can only cite passages it was given. Invented
  citations are removed before the user sees them.
- **No evidence, no answer.** If the indexed sources don't cover the question, it says so and shows
  the closest files.
- **No number without a source.** Every figure below comes from a saved result file that records the
  hardware and the commit.

The default corpus is [FastAPI](https://github.com/fastapi/fastapi) 0.169.1: its English docs, source
code and example code. Other public GitHub repositories can be indexed too.

## How it works

```mermaid
flowchart TB
    subgraph Ingestion
        repo[GitHub repo at a pinned commit] --> split[Split by heading, function or class]
        split --> diff{New or changed?}
        diff -->|yes| embed[Embed with BGE and weight terms for BM25]
        diff -->|no| skip[Keep the stored vector]
    end

    embed --> qdrant[(Qdrant)]

    subgraph Question
        ask[Question] --> rewrite[Rewrite follow-ups]
        rewrite --> dense[Dense search, top 30]
        rewrite --> bm25[BM25 search, top 30]
        dense --> fuse[Reciprocal Rank Fusion]
        bm25 --> fuse
        fuse --> rerank[Cross-encoder reranks 30 to 6]
        rerank --> enough{Enough evidence?}
        enough -->|no| refuse[Say so and show the closest files]
        enough -->|yes| llm[LLM streams an answer]
        llm --> check[Check every citation]
        check --> answer[Answer with GitHub permalinks]
    end

    qdrant --> dense
    qdrant --> bm25
```

- **Backend:** Python 3.12, FastAPI, Qdrant, and SQLite for request traces and eval runs
- **Models:** `bge-small-en-v1.5` and `ms-marco-MiniLM-L-6-v2` run locally. Claude writes the answers;
  Gemini can be selected for development.
- **Frontend:** React and TypeScript
- **No LangChain or LlamaIndex.** Chunking, BM25 weights, rank fusion, citation checks and metrics are
  written and tested here.

[docs/decisions.md](docs/decisions.md) explains each major choice, with the alternative and the
trade-off.

## Evaluation

The dataset has 60 questions: 20 about the docs, 20 about code, 10 that need several files, and 10 that
the sources can't answer. Settings are tuned on 20 of them, and the other 40 are kept for the final
score.

**Final scores are pending.** The questions were drafted with an LLM and still have to be verified by
hand. Until then, the code refuses to score the test split.

| Mode | Recall@5 | Recall@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| dense | pending | pending | pending | pending |
| bm25 | pending | pending | pending | pending |
| hybrid | pending | pending | pending | pending |
| hybrid_rerank | pending | pending | pending | pending |

An LLM judge scores faithfulness and correctness against a [written rubric](evals/rubric.md). The judge
is itself compared with 15 answers scored by hand. In CI, a change fails if Recall@5 on the development
questions drops by more than 3 points.

## Latency

Retrieval for 100 different questions, reranking 30 passages:

| Concurrent requests | Cache | p50 | p95 | p99 | Target for p95 |
|---|---|---|---|---|---|
| 1 | cold | 385 ms | 542 ms | 623 ms | 500 ms, missed |
| 5 | cold | 1,451 ms | 1,860 ms | 1,932 ms | 500 ms, missed |
| 10 | cold | 2,957 ms | 4,608 ms | 4,988 ms | 500 ms, missed |
| 1 | warm | 1 ms | 1 ms | 1 ms | 500 ms, met |
| 10 | warm | 7 ms | 14 ms | 18 ms | 500 ms, met |

<sub>Apple M1, 8 GB RAM, commit `c346c6b`, measured inside one process without HTTP.
[Full results](benchmarks/results/20261229T035327-retrieval.md)</sub>

**Reranking is the bottleneck.** Its p95 is 516 ms, out of 542 ms for the whole retrieval. It uses the
entire CPU, so more users simply queue: throughput stays around 3 searches per second. Reranking fewer passages is the obvious fix, and
waits for verified questions to show what it costs in quality.

**First token:** the target is a p95 under 2.5 s. Only Gemini's free tier has been measured so far, with
40 questions, one at a time and a cold cache: p50 2.1 s, p95 8.7 s. Most of that was spent waiting for
the provider. Claude hasn't been measured yet.

<sub>Apple M1, 8 GB RAM, commit `8688ef3` plus changes that were committed later as `60bdd4a`.
[Full results](benchmarks/results/20261228T190606-full.md)</sub>

## Three failure cases

All three come from the
[development run](evals/results/20261228T180531-dev-draft.json), answered by `gemini-3.5-flash-lite`.
You can reproduce the rankings in the Inspector.

### 1. The reranker buries the right function

> How is the default operation ID of a route put together?

The answer is in `generate_unique_id`. It is 1st after fusion, but the reranker moves it to 11th. The
model gets only the first 6 passages, so it never sees the function.

**Cause:** the reranker was trained on web search passages. It prefers text that talks *about* operation
IDs, like the long parameter descriptions of `APIRouter.put`, over six lines of code that build one.

![The Inspector shows the drop from 1st to 11th](docs/images/inspector.jpg)

### 2. The code never uses the question's words

> When extra OpenAPI response data is merged into a dictionary, what happens to two lists under the
> same key?

`deep_dict_update` joins the lists. No search mode finds it in its first 10 results, and the app says it
can't find the answer.

**Cause:** the function has no docstring, and its code never mentions merging, responses or OpenAPI.
BM25 has almost nothing to match, and the embedding of the bare code is closer to other passages.
Refusing is the right reaction to the missing evidence, but the answer was in the index.

### 3. Every citation is right, and the answer is still incomplete

> Which status codes does the code treat as not allowed to have a response body?

The answer correctly names 1xx, 204 and 304, citing the docs. The code also excludes 205.

**Cause:** the function that decides this is 5th after fusion but 7th after reranking, just outside the 6
passages the model gets. A docs page that covers most of the answer ranks first. Citation checks prove
that a source was retrieved, not that nothing is missing. That is why correctness is scored separately.

## Limitations

- **The final evaluation is open**, as described above. All answers so far came from Gemini, not Claude.
- **One small server handles only a few users at once**, because of the CPU time for reranking.
- **Only Python is split by its syntax.** Other languages are cut into overlapping line windows.
- **BM25 doesn't know word forms.** "dependency" doesn't match "dependencies"; dense search has to cover
  that.
- **Prompt injection is contained, not solved.** Text planted in a repository can still cause a wrong
  answer. It can't add fake citations, load images or trigger actions.
- **FastAPI's release notes and tests aren't indexed**, so questions about version history are refused.
- **Only public GitHub repositories** can be indexed, and the server answers for one of them at a time.

## Run it

You need Docker and an API key from [Anthropic](https://platform.claude.com) or
[Google AI Studio](https://aistudio.google.com/apikey).

```bash
git clone https://github.com/Akashkr28/RepoLens.git
cd RepoLens
cp .env.example .env    # then add your key
make stack
```

For Gemini, also set `REPOLENS_LLM_PROVIDER=gemini`. The first start builds the image and indexes FastAPI,
which takes several minutes. Then open <http://localhost:8010>.

### Development

This needs [uv](https://docs.astral.sh/uv/) and Node 22 as well.

```bash
make ingest    # index FastAPI
make serve     # API on http://localhost:8010
make web       # web app on http://localhost:5173, in a second terminal
```

| Command | What it does |
|---|---|
| `make lint typecheck test test-web` | All checks that need no services |
| `make test-integration` | Tests with the real Qdrant and local models |
| `make test-live` | Tests with the real LLM |
| `make review` | Verify the eval questions by hand |
| `make eval` | Score the development split |
| `make eval-test` | Score the test split, once it is verified |
| `make bench` | Measure retrieval latency, free of charge |

To look at another repository:

```bash
uv run repolens ingest https://github.com/pallets/itsdangerous
uv run repolens search "How do I sign data?" --url https://github.com/pallets/itsdangerous
```

To let the server answer for it, set `REPOLENS_REPO=pallets/itsdangerous`.

[docs/deployment.md](docs/deployment.md) covers a public server with HTTPS, a daily spending cap,
measured memory use and host prices.
