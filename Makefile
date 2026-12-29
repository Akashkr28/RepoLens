.PHONY: up lint test test-integration test-live ingest serve review eval eval-test eval-retrieval gate baseline bench bench-llm web test-web

up:
	docker compose up -d --wait

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

test-integration: up
	uv run pytest -m integration

# Calls the real API of the provider set in .env. Claude calls cost a little.
test-live: up
	uv run pytest -m live

ingest: up
	uv run repolens ingest --corpus corpora/fastapi.toml

serve: up
	uv run uvicorn --factory repolens.api.app:create_app --port 8010

# Verify the golden questions by hand
review:
	uv run python -m repolens.evals review

# Development split: retrieval in all four modes, plus answers. Calls the LLM set in .env.
eval: up
	uv run python -m repolens.evals run

# Test split. Refuses to run until every test question is verified.
eval-test: up
	uv run python -m repolens.evals run --split test

# No API key needed
eval-retrieval: up
	uv run python -m repolens.evals run --answer-modes

gate:
	uv run python -m repolens.evals gate

baseline:
	uv run python -m repolens.evals gate --update

# Retrieval latency at concurrency 1, 5 and 10. Free.
bench: up
	uv run python -m repolens.bench

# The same with real answers. Prints the estimated cost and asks before it starts.
bench-llm: up
	uv run python -m repolens.bench --llm

# The web interface, at http://localhost:5173. Needs `make serve` in another terminal.
web:
	npm --prefix frontend install
	npm --prefix frontend run dev

test-web:
	npm --prefix frontend run check
	npm --prefix frontend test
