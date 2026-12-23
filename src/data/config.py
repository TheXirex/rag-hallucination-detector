"""Configuration schema and loader for the data pipeline."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from src.config import PROJECT_ROOT, load_yaml_config

DEFAULT_DATA_CONFIG_PATH = PROJECT_ROOT / "configs" / "data.yaml"


class DataSourceConfig(BaseModel):
    """Remote URLs for downloading the RAGTruth dataset."""

    response_url: str = Field(..., min_length=1)
    source_info_url: str = Field(..., min_length=1)
    timeout_seconds: int = Field(default=120, gt=0)


class DataPathsConfig(BaseModel):
    """Local filesystem paths for raw and processed data."""

    raw_dir: Path
    processed_dir: Path


class PreprocessingConfig(BaseModel):
    """Filtering and splitting parameters."""

    filter_quality: str | None = Field(default="good")
    val_ratio: float = Field(default=0.1, gt=0.0, lt=0.5)
    random_seed: int = Field(default=42, ge=0)


class EdaConfig(BaseModel):
    """Parameters for exploratory data analysis."""

    max_token_threshold: int = Field(default=4096, gt=0)
    tokenizer_models: list[str] = Field(default_factory=list)


class DataPipelineConfig(BaseModel):
    """Top-level configuration parsed from configs/data.yaml."""

    source: DataSourceConfig
    paths: DataPathsConfig
    preprocessing: PreprocessingConfig
    eda: EdaConfig


def load_data_config(path: Path = DEFAULT_DATA_CONFIG_PATH) -> DataPipelineConfig:
    """Load and validate the data pipeline configuration."""
    return load_yaml_config(path, DataPipelineConfig)
