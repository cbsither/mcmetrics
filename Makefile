.PHONY: install install-dev lint format typecheck test test-cov check clean

install:
	uv sync

install-dev:
	uv sync --extra dev --extra plotting

lint:
	uv run ruff check --fix mcmetrics/ tests/

format:
	uv run ruff format mcmetrics/ tests/
	uv run ruff check --fix mcmetrics/ tests/

typecheck:
	uv run mypy mcmetrics/

test:
	uv run pytest

test-cov:
	uv run pytest --cov=mcmetrics --cov-report=term-missing

check: lint typecheck test

clean:
	rm -rf .mypy_cache .pytest_cache .ruff_cache __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
