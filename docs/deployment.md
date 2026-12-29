# Deployment

## What it needs

Measured with Docker on an Apple M1; the raw numbers are in
[benchmarks/results/20261229-docker.json](../benchmarks/results/20261229-docker.json).

| Container | Idle | Highest seen |
|---|---|---|
| App, with both models loaded | 563 MiB | 748 MiB |
| Qdrant, with 3,855 chunks | 201 MiB | 297 MiB |
| Ingestion, only while indexing | - | 924 MiB |

- **Memory:** about 1 GB while running. 2 GB is enough; re-indexing next to the running app needs
  most of that.
- **Disk:** the image takes 2.7 GB. Allow 10 GB.
- **CPU is the real limit.** With the containers pinned to two M1 cores, one search took:

| Reranked chunks | p50 | p95 |
|---|---|---|
| 30 | 2,357 ms | 3,033 ms |
| 10 | 912 ms | 1,149 ms |

Shared cloud cores are usually slower than M1 cores, so expect more than this.

## Which host

Prices read from the providers' pages on 2026-12-29, without tax.

| Host | Size | Price per month | Note |
|---|---|---|---|
| Hetzner CX23 | 2 vCPU, 4 GB | €5.99 | Cheapest, but shown as unavailable that day |
| DigitalOcean Basic | 2 vCPU, 2 GB | $18 | Recommended if Hetzner has none |
| DigitalOcean Basic | 2 vCPU, 4 GB | $24 | More room for re-indexing |
| Fly.io shared-cpu-2x | 2 GB | $13.39, plus storage | Doesn't run Docker Compose directly |

**Recommendation:** a Hetzner CX23 if you can order one, otherwise the $18 DigitalOcean server. Both
are plain Linux servers, so the steps below are the same.

## Steps

1. Create the server with Ubuntu, and install Docker with the Compose plugin and Git. Allow only
   ports 22, 80 and 443 in the firewall.
2. Point a domain name at the server's address.
3. Clone your repository on the server, run `cp .env.example .env`, and set in `.env`:

   ```
   ANTHROPIC_API_KEY=...
   REPOLENS_DOMAIN=repolens.example.com
   REPOLENS_DEMO_MODE=true
   REPOLENS_DAILY_SPEND_CAP_USD=1.0
   REPOLENS_ANSWER_MAX_TOKENS=3000
   REPOLENS_RERANK_CANDIDATES=10
   REPOLENS_HEAVY_REQUESTS_PER_MINUTE=10
   REPOLENS_MAX_RUNNING_REQUESTS=3
   ```

4. Run `make public`. The first start builds the image and indexes the corpus. Indexing alone took
   about 4 minutes on the M1.
5. Open `https://<your domain>/ready`. It should answer `"ready": true`.

To update, run `git pull` and `make public` again. Only changed chunks are embedded.

## Keeping the cost under control

- Before each model call, the app reserves the most it could cost. If that would exceed
  `REPOLENS_DAILY_SPEND_CAP_USD`, the call isn't made. The day changes at midnight UTC.
- A lower `REPOLENS_ANSWER_MAX_TOKENS` makes reservations smaller, so more of the cap can be used.
- Also set a monthly spend limit in the Anthropic Console, with a separate key for the demo. That
  still protects you if this code has a bug or the key leaks.
- Costs are calculated from the prices in `config.py`. Update them when prices change.
