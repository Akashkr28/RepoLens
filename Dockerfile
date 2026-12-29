FROM node:22-slim AS web
WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm
# git reads the ingested repo, for ingestion and for the source panel.
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.4 /uv /usr/local/bin/uv

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/models PATH=/app/.venv/bin:$PATH

# Dependencies first, so that a change to the code doesn't install them again.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --no-cache

# The models are part of the image, so the server starts without a download.
RUN python -c "from repolens.config import Settings; from repolens.embedder import BgeEmbedder; \
from repolens.retrieval.reranker import CrossEncoderReranker; s = Settings(); \
BgeEmbedder(s.embed_model, s.embed_revision); CrossEncoderReranker(s.rerank_model, s.rerank_revision)"
ENV HF_HUB_OFFLINE=1

COPY corpora/ corpora/
COPY evals/results/ evals/results/
COPY --from=web /web/dist frontend/dist

RUN useradd --create-home app && mkdir data && chown app data
USER app
EXPOSE 8010
HEALTHCHECK --interval=15s --timeout=3s --start-period=60s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health', timeout=2)"]
# The exec form, so that uvicorn receives the stop signal and can finish running answers.
CMD ["uvicorn", "--factory", "repolens.api.app:production_app", "--host", "0.0.0.0", "--port", "8010", "--timeout-graceful-shutdown", "20"]
