# rag-hallucination-detector

Given a `(Context, Question, Answer)` tuple, the detector classifies whether the answer contains hallucinations, identifies granular error categories, and localizes unsupported or contradicted spans.

## Repository Structure

```text
rag-hallucination-detector/
├── src/
│   └── config.py                # Shared runtime settings and YAML config loader
├── tests/
│   └── test_config.py           # Configuration utility tests
├── Makefile
├── pyproject.toml
└── .env.example
```

## Quickstart

### 1. Install dependencies

```bash
uv sync
```

### 2. Configure environment variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

```env
MLFLOW_TRACKING_URI=sqlite:///mlflow.db
MLFLOW_EXPERIMENT_NAME=rag-hallucination-detector
```

### 3. Run checks and tests

```bash
uv run ruff check src tests
uv run pytest
```

### 4. Launch MLflow UI (optional)

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
