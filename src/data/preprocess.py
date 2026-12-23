"""Preprocess raw RAGTruth data into leakage-free train, validation, and test splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sklearn.model_selection import StratifiedGroupKFold

from src.data.config import DEFAULT_DATA_CONFIG_PATH, DataPipelineConfig, load_data_config
from src.data.download import resolve_path
from src.data.schemas import AnnotatedSpan, RAGTruthRecord, SpanErrorType

LABEL_TYPE_MAP: dict[str, SpanErrorType] = {
    "Evident Conflict": "evident_conflict",
    "Subtle Conflict": "subtle_conflict",
    "Evident Baseless Info": "evident_baseless",
    "Subtle Baseless Info": "subtle_baseless",
}

SUMMARY_QUESTION = "Summarize the provided context accurately."
DATA2TXT_QUESTION = "Write an accurate overview based only on the provided structured data."


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of raw dictionaries."""
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_records_jsonl(path: Path) -> list[RAGTruthRecord]:
    """Load and validate processed RAGTruth records from a UTF-8 JSONL file."""
    with path.open("r", encoding="utf-8") as handle:
        return [RAGTruthRecord.model_validate_json(line) for line in handle if line.strip()]


def write_records_jsonl(path: Path, records: Sequence[RAGTruthRecord]) -> None:
    """Serialize validated RAGTruth records to a UTF-8 JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")


def extract_context_and_question(source_record: dict[str, Any]) -> tuple[str, str]:
    """Extract normalized (context, question) strings for each RAGTruth task type."""
    task_type = source_record["task_type"]
    source_info = source_record["source_info"]

    if task_type == "QA":
        if not isinstance(source_info, dict):
            msg = f"Expected dict source_info for QA, got {type(source_info).__name__}"
            raise ValueError(msg)
        passages = source_info["passages"]
        context = "\n\n".join(passages) if isinstance(passages, list) else str(passages)
        question = str(source_info["question"]).strip()
        return context.strip(), question

    if task_type == "Summary":
        context = str(source_info).strip()
        return context, SUMMARY_QUESTION

    if task_type == "Data2txt":
        context = (
            json.dumps(source_info, ensure_ascii=False)
            if isinstance(source_info, (dict, list))
            else str(source_info)
        ).strip()
        return context, DATA2TXT_QUESTION

    msg = f"Unsupported RAGTruth task_type: {task_type}"
    raise ValueError(msg)


def normalize_spans(raw_labels: list[dict[str, Any]]) -> list[AnnotatedSpan]:
    """Normalize raw RAGTruth span annotations and sort them in reading order."""
    spans: list[AnnotatedSpan] = []
    for label in raw_labels:
        raw_type = label["label_type"]
        if raw_type not in LABEL_TYPE_MAP:
            msg = f"Unknown RAGTruth label_type: {raw_type}"
            raise ValueError(msg)
        spans.append(
            AnnotatedSpan(
                text=str(label["text"]),
                error_type=LABEL_TYPE_MAP[raw_type],
                start=int(label["start"]),
                end=int(label["end"]),
            )
        )
    spans.sort(key=lambda s: (s.start, s.end, s.error_type, s.text))
    return spans


def build_records(
    responses: list[dict[str, Any]],
    source_records: list[dict[str, Any]],
    filter_quality: str | None = "good",
) -> tuple[list[RAGTruthRecord], dict[str, Any]]:
    """Join response and source records, apply quality filtering, and validate schemas."""
    source_map = {str(item["source_id"]): item for item in source_records}
    quality_counts = Counter(str(item.get("quality", "unknown")) for item in responses)

    records: list[RAGTruthRecord] = []
    dropped_quality = 0

    for resp in responses:
        if filter_quality is not None and resp.get("quality") != filter_quality:
            dropped_quality += 1
            continue

        source_id = str(resp["source_id"])
        if source_id not in source_map:
            msg = f"Missing source_id {source_id} referenced by response {resp.get('id')}"
            raise KeyError(msg)

        source_rec = source_map[source_id]
        context, question = extract_context_and_question(source_rec)
        spans = normalize_spans(resp.get("labels", []))

        records.append(
            RAGTruthRecord(
                id=str(resp["id"]),
                source_id=source_id,
                task_type=source_rec["task_type"],
                source_dataset=str(source_rec.get("source", "")),
                model=str(resp.get("model", "")),
                original_split=resp["split"],
                context=context,
                question=question,
                answer=str(resp["response"]),
                is_hallucinated=len(spans) > 0,
                spans=spans,
            )
        )

    stats = {
        "raw_response_count": len(responses),
        "raw_source_count": len(source_records),
        "quality_counts": dict(quality_counts),
        "filter_quality": filter_quality,
        "dropped_quality_count": dropped_quality,
        "kept_record_count": len(records),
    }
    return records, stats


def assert_no_source_leakage(
    train: Sequence[RAGTruthRecord],
    val: Sequence[RAGTruthRecord],
    test: Sequence[RAGTruthRecord],
) -> None:
    """Verify that source_id sets are strictly disjoint across train, val, and test."""
    train_ids = {r.source_id for r in train}
    val_ids = {r.source_id for r in val}
    test_ids = {r.source_id for r in test}

    overlaps = {
        "train_val": len(train_ids & val_ids),
        "train_test": len(train_ids & test_ids),
        "val_test": len(val_ids & test_ids),
    }
    if any(count > 0 for count in overlaps.values()):
        msg = f"Detected source_id leakage across splits: {overlaps}"
        raise ValueError(msg)


def split_train_val_test(
    records: Sequence[RAGTruthRecord],
    val_ratio: float = 0.1,
    random_seed: int = 42,
) -> tuple[list[RAGTruthRecord], list[RAGTruthRecord], list[RAGTruthRecord]]:
    """Preserve official test split and group-stratify official train into train/val."""
    train_pool = [r for r in records if r.original_split == "train"]
    test_records = [r for r in records if r.original_split == "test"]

    if not train_pool:
        msg = "No records found with original_split == 'train'"
        raise ValueError(msg)
    if not test_records:
        msg = "No records found with original_split == 'test'"
        raise ValueError(msg)

    n_splits = max(2, round(1.0 / val_ratio))
    groups = [r.source_id for r in train_pool]
    strata = [f"{r.task_type}_{int(r.is_hallucinated)}" for r in train_pool]

    splitter = StratifiedGroupKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_seed,
    )
    train_idx, val_idx = next(splitter.split(train_pool, strata, groups))

    train_records = [train_pool[i] for i in train_idx]
    val_records = [train_pool[i] for i in val_idx]

    assert_no_source_leakage(train_records, val_records, test_records)
    return train_records, val_records, test_records


def summarize_split(records: Sequence[RAGTruthRecord]) -> dict[str, Any]:
    """Compute concise counts and class balance for a dataset split."""
    total = len(records)
    hallucinated = sum(1 for r in records if r.is_hallucinated)
    by_task: dict[str, dict[str, Any]] = {}
    for task in sorted({r.task_type for r in records}):
        task_rows = [r for r in records if r.task_type == task]
        task_hal = sum(1 for r in task_rows if r.is_hallucinated)
        by_task[task] = {
            "count": len(task_rows),
            "hallucinated": task_hal,
            "hallucination_rate": round(task_hal / len(task_rows), 4) if task_rows else 0.0,
        }

    return {
        "count": total,
        "unique_sources": len({r.source_id for r in records}),
        "hallucinated": hallucinated,
        "clean": total - hallucinated,
        "hallucination_rate": round(hallucinated / total, 4) if total else 0.0,
        "by_task": by_task,
    }


def preprocess_ragtruth(cfg: DataPipelineConfig) -> dict[str, Any]:
    """Run the full RAGTruth preprocessing and splitting pipeline."""
    raw_dir = resolve_path(cfg.paths.raw_dir)
    processed_dir = resolve_path(cfg.paths.processed_dir)

    responses = read_jsonl(raw_dir / "response.jsonl")
    source_records = read_jsonl(raw_dir / "source_info.jsonl")

    records, build_stats = build_records(
        responses=responses,
        source_records=source_records,
        filter_quality=cfg.preprocessing.filter_quality,
    )
    train_records, val_records, test_records = split_train_val_test(
        records=records,
        val_ratio=cfg.preprocessing.val_ratio,
        random_seed=cfg.preprocessing.random_seed,
    )

    write_records_jsonl(processed_dir / "train.jsonl", train_records)
    write_records_jsonl(processed_dir / "val.jsonl", val_records)
    write_records_jsonl(processed_dir / "test.jsonl", test_records)

    summary = {
        "build_stats": build_stats,
        "val_ratio_target": cfg.preprocessing.val_ratio,
        "random_seed": cfg.preprocessing.random_seed,
        "splits": {
            "train": summarize_split(train_records),
            "val": summarize_split(val_records),
            "test": summarize_split(test_records),
        },
    }
    summary_path = processed_dir / "split_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess and split the RAGTruth dataset.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_DATA_CONFIG_PATH,
        help="Path to data YAML configuration.",
    )
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    summary = preprocess_ragtruth(cfg)

    for split_name, info in summary["splits"].items():
        print(
            f"[{split_name}] rows={info['count']} "
            f"sources={info['unique_sources']} "
            f"hallucination_rate={info['hallucination_rate']:.2%}"
        )


if __name__ == "__main__":
    main()
