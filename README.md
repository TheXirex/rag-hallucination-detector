# rag-hallucination-detector

Low-latency, high-precision RAG hallucination detection pipeline with structured JSON outputs.

Given a `(Context, Question, Answer)` tuple, the detector classifies whether the answer contains hallucinations, identifies granular error categories (`evident_conflict`, `subtle_conflict`, `evident_baseless`, `subtle_baseless`), and localizes unsupported or contradicted spans.

## Tech Stack

- **Environment & Packaging:** `uv`, Python 3.11+
- **Schemas & Configuration:** `pydantic` (v2), `pydantic-settings`, `pyyaml`
- **Prompt Templating:** `jinja2` (`StrictUndefined`, SHA-256 prompt fingerprinting)
- **Data & Tokenization:** `datasets`, `scikit-learn`, `tokenizers`
- **Experiment Tracking:** `mlflow`
- **Quality & Testing:** `ruff`, `pytest`

## Repository Structure

```text
rag-hallucination-detector/
├── configs/
│   └── data.yaml                 # RAGTruth download, split, and EDA parameters
├── src/
│   ├── config.py                 # Shared runtime settings and YAML config loader
│   ├── data/
│   │   ├── config.py             # Data pipeline Pydantic config schema
│   │   ├── download.py           # Download raw RAGTruth JSONL files
│   │   ├── eda.py                # Class balance, span audit, and SFT token length CLI
│   │   ├── preprocess.py         # Clean, validate, and group-stratified split
│   │   └── schemas.py            # Strict Pydantic schemas for records and outputs
│   └── prompts/
│       ├── manager.py            # Jinja2 PromptManager with fingerprinting & filters
│       └── templates/
│           ├── system.j2         # System instructions (<150 tokens)
│           └── user.j2           # Sanitized XML-delimited user input template
├── tests/
│   ├── test_config.py            # Shared configuration utility tests
│   ├── test_data.py              # Data pipeline, splitting, and EDA tests
│   └── test_schemas_prompts.py   # Output schema invariants and PromptManager tests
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

### 3. Download, preprocess, and inspect RAGTruth

```bash
uv run python -m src.data.download
uv run python -m src.data.preprocess
uv run python -m src.data.eda
```

Processed splits (`train.jsonl`, `val.jsonl`, `test.jsonl`) and EDA reports (`eda_report.json`, `eda_report.md`) are written to `data/processed/ragtruth/`.

### 4. Run checks and tests

```bash
uv run ruff check src tests
uv run pytest
```

### 5. Launch MLflow UI (optional)

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```
