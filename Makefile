.PHONY: install lint format test mlflow-ui

install:
	uv sync

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

test:
	uv run pytest

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
