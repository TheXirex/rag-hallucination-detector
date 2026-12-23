"""Download raw RAGTruth dataset files."""

from __future__ import annotations

import argparse
from pathlib import Path

import requests

from src.config import PROJECT_ROOT
from src.data.config import DEFAULT_DATA_CONFIG_PATH, DataPipelineConfig, load_data_config


def resolve_path(path: Path) -> Path:
    """Resolve relative paths against the project root."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def download_file(url: str, destination: Path, timeout_seconds: int = 120) -> Path:
    """Stream a remote file to disk atomically via a temporary file."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(f"{destination.suffix}.part")

    response = requests.get(url, stream=True, timeout=timeout_seconds)
    response.raise_for_status()

    with tmp_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            if chunk:
                handle.write(chunk)

    if tmp_path.stat().st_size == 0:
        tmp_path.unlink(missing_ok=True)
        msg = f"Downloaded empty file from {url}"
        raise ValueError(msg)

    tmp_path.replace(destination)
    return destination


def download_ragtruth(cfg: DataPipelineConfig, force: bool = False) -> dict[str, Path]:
    """Download RAGTruth response.jsonl and source_info.jsonl into raw_dir."""
    raw_dir = resolve_path(cfg.paths.raw_dir)
    targets = {
        "response": (cfg.source.response_url, raw_dir / "response.jsonl"),
        "source_info": (cfg.source.source_info_url, raw_dir / "source_info.jsonl"),
    }

    downloaded: dict[str, Path] = {}
    for name, (url, dest) in targets.items():
        if dest.exists() and dest.stat().st_size > 0 and not force:
            print(f"[skip] {name} already exists at {dest}")
        else:
            print(f"[download] {name} <- {url}")
            download_file(url, dest, timeout_seconds=cfg.source.timeout_seconds)
            size_mb = dest.stat().st_size / (1024 * 1024)
            print(f"[ok] saved {dest} ({size_mb:.2f} MB)")
        downloaded[name] = dest

    return downloaded


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the raw RAGTruth dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_DATA_CONFIG_PATH,
        help="Path to data YAML configuration.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if they already exist locally.",
    )
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    download_ragtruth(cfg, force=args.force)


if __name__ == "__main__":
    main()
