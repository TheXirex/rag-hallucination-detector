"""Unit tests for shared configuration utilities."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from src.config import AppSettings, load_yaml_config


class _SampleConfig(BaseModel):
    name: str
    seed: int = 42


def test_load_yaml_config_valid(tmp_path: Path) -> None:
    cfg_path = tmp_path / "sample.yaml"
    cfg_path.write_text("name: ragtruth\nseed: 7\n", encoding="utf-8")

    cfg = load_yaml_config(cfg_path, _SampleConfig)

    assert cfg.name == "ragtruth"
    assert cfg.seed == 7


def test_load_yaml_config_missing_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.yaml"

    with pytest.raises(FileNotFoundError):
        load_yaml_config(missing_path, _SampleConfig)


def test_load_yaml_config_non_mapping_root(tmp_path: Path) -> None:
    cfg_path = tmp_path / "list.yaml"
    cfg_path.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected mapping"):
        load_yaml_config(cfg_path, _SampleConfig)


def test_load_yaml_config_validation_error(tmp_path: Path) -> None:
    cfg_path = tmp_path / "invalid.yaml"
    cfg_path.write_text("seed: not-an-int\n", encoding="utf-8")

    with pytest.raises(ValidationError):
        load_yaml_config(cfg_path, _SampleConfig)


def test_app_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///custom.db")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "custom-exp")

    settings = AppSettings(_env_file=None)

    assert settings.mlflow_tracking_uri == "sqlite:///custom.db"
    assert settings.mlflow_experiment_name == "custom-exp"
