.PHONY: up lint test test-integration ingest

up:
	docker compose up -d --wait

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

test-integration: up
	uv run pytest -m integration

ingest: up
	uv run repolens ingest --corpus corpora/fastapi.toml
