"""Shared runtime settings and YAML configuration loader."""

from __future__ import annotations

from pathlib import Path
from typing import TypeVar

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent

TConfig = TypeVar("TConfig", bound=BaseModel)


class AppSettings(BaseSettings):
    """Runtime settings loaded from environment variables and optional .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    mlflow_tracking_uri: str = Field(
        default="sqlite:///mlflow.db",
        alias="MLFLOW_TRACKING_URI",
    )
    mlflow_experiment_name: str = Field(
        default="rag-hallucination-detector",
        alias="MLFLOW_EXPERIMENT_NAME",
    )


def load_yaml_config(path: Path, schema: type[TConfig]) -> TConfig:
    """Load and validate a YAML configuration file against a Pydantic model."""
    if not path.exists():
        msg = f"Configuration file not found: {path}"
        raise FileNotFoundError(msg)

    raw_data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        msg = f"Expected mapping at root of {path}, got {type(raw_data).__name__}"
        raise ValueError(msg)

    return schema.model_validate(raw_data)
