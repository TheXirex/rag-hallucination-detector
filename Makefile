.PHONY: install lint format test data eda mlflow-ui

install:
	uv sync

lint:
	uv run ruff check src tests

format:
	uv run ruff format src tests

test:
	uv run pytest

data:
	uv run python -m src.data.download
	uv run python -m src.data.preprocess

eda:
	uv run python -m src.data.eda

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
