"""Exploratory data analysis CLI for processed RAGTruth splits."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from src.data.config import DEFAULT_DATA_CONFIG_PATH, DataPipelineConfig, load_data_config
from src.data.download import resolve_path
from src.data.preprocess import assert_no_source_leakage, read_jsonl, summarize_split


def has_overlapping_spans(spans: list[dict[str, Any]]) -> bool:
    """Return True if any two spans have overlapping [start, end) character intervals."""
    if len(spans) < 2:
        return False
    ordered = sorted(spans, key=lambda s: (int(s["start"]), int(s["end"])))
    for prev, curr in zip(ordered, ordered[1:], strict=False):
        if int(curr["start"]) < int(prev["end"]):
            return True
    return False


def audit_annotations(records: list[dict[str, Any]]) -> dict[str, int]:
    """Audit span annotation quality across a list of processed records."""
    overlapping_records = 0
    empty_span_texts = 0
    offset_mismatches = 0
    substring_mismatches = 0
    label_inconsistencies = 0
    total_spans = 0

    for record in records:
        spans = record.get("spans", [])
        answer = str(record.get("answer", ""))
        is_hallucinated = bool(record.get("is_hallucinated", False))

        if is_hallucinated != (len(spans) > 0):
            label_inconsistencies += 1

        if has_overlapping_spans(spans):
            overlapping_records += 1

        for span in spans:
            total_spans += 1
            text = str(span.get("text", ""))
            start = int(span.get("start", -1))
            end = int(span.get("end", -1))

            if not text.strip():
                empty_span_texts += 1

            if start < 0 or end > len(answer) or answer[start:end] != text:
                offset_mismatches += 1
                if text not in answer:
                    substring_mismatches += 1

    return {
        "total_spans": total_spans,
        "overlapping_span_records": overlapping_records,
        "empty_span_text_count": empty_span_texts,
        "offset_mismatch_count": offset_mismatches,
        "substring_mismatch_count": substring_mismatches,
        "label_span_inconsistency_count": label_inconsistencies,
    }


def compute_error_type_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Count occurrences of each normalized hallucination error type."""
    counts = Counter(
        str(span["error_type"]) for record in records for span in record.get("spans", [])
    )
    return dict(sorted(counts.items()))


def format_sample_text(record: dict[str, Any]) -> str:
    """Combine context, question, and answer for token length estimation."""
    return (
        f"<context>{record['context']}</context>\n"
        f"<question>{record['question']}</question>\n"
        f"<answer>{record['answer']}</answer>"
    )


def summarize_lengths(lengths: list[int], threshold: int) -> dict[str, Any]:
    """Compute distribution percentiles and threshold overflow stats."""
    if not lengths:
        return {
            "count": 0,
            "min": 0,
            "mean": 0.0,
            "p50": 0,
            "p90": 0,
            "p95": 0,
            "p99": 0,
            "max": 0,
            "threshold": threshold,
            "over_threshold_count": 0,
            "over_threshold_pct": 0.0,
        }

    arr = np.asarray(lengths, dtype=np.int64)
    over = int(np.sum(arr > threshold))
    return {
        "count": int(arr.size),
        "min": int(np.min(arr)),
        "mean": round(float(np.mean(arr)), 1),
        "p50": int(np.percentile(arr, 50)),
        "p90": int(np.percentile(arr, 90)),
        "p95": int(np.percentile(arr, 95)),
        "p99": int(np.percentile(arr, 99)),
        "max": int(np.max(arr)),
        "threshold": threshold,
        "over_threshold_count": over,
        "over_threshold_pct": round(100.0 * over / int(arr.size), 2),
    }


def compute_token_length_stats(
    records: list[dict[str, Any]],
    tokenizer_models: list[str],
    threshold: int,
) -> dict[str, dict[str, Any]]:
    """Measure token length distributions using Hugging Face fast tokenizers."""
    texts = [format_sample_text(r) for r in records]
    results: dict[str, dict[str, Any]] = {}

    for model_id in tokenizer_models:
        raw_tokenizer = Tokenizer.from_pretrained(model_id)
        tokenizer = raw_tokenizer.compile() if hasattr(raw_tokenizer, "compile") else raw_tokenizer
        encodings = tokenizer.encode_batch(texts)
        lengths = [len(enc.ids) for enc in encodings]
        results[model_id] = summarize_lengths(lengths, threshold=threshold)

    return results


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render the EDA report dictionary as a concise Markdown document."""
    lines: list[str] = ["# RAGTruth Exploratory Data Analysis", ""]

    build_stats = report.get("build_stats")
    if build_stats:
        lines.extend(
            [
                "## Filtering Summary",
                "",
                f"- Raw responses: `{build_stats['raw_response_count']}`",
                f"- Raw unique sources: `{build_stats['raw_source_count']}`",
                f"- Quality filter: `{build_stats['filter_quality']}` "
                f"(dropped `{build_stats['dropped_quality_count']}`)",
                f"- Kept records: `{build_stats['kept_record_count']}`",
                f"- Raw quality counts: `{build_stats['quality_counts']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## Split Balance & Leakage Check",
            "",
            f"- Source leakage detected: `{report['source_leakage_detected']}`",
            "",
            "| Split | Rows | Unique Sources | Hallucinated | Clean | Hallucination Rate |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for split_name, info in report["splits"].items():
        lines.append(
            f"| {split_name} | {info['count']} | {info['unique_sources']} | "
            f"{info['hallucinated']} | {info['clean']} | {info['hallucination_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Class Balance by Task Type (All Kept Splits)",
            "",
            "| Task Type | Rows | Hallucinated | Hallucination Rate |",
            "| :--- | ---: | ---: | ---: |",
        ]
    )
    for task_name, info in report["overall"]["by_task"].items():
        lines.append(
            f"| {task_name} | {info['count']} | {info['hallucinated']} | "
            f"{info['hallucination_rate']:.2%} |"
        )

    lines.extend(
        [
            "",
            "## Error Type Distribution",
            "",
            "| Error Type | Span Count |",
            "| :--- | ---: |",
        ]
    )
    for error_type, count in report["error_type_counts"].items():
        lines.append(f"| `{error_type}` | {count} |")

    audit = report["annotation_audit"]
    lines.extend(
        [
            "",
            "## Annotation Quality Audit",
            "",
            f"- Total spans: `{audit['total_spans']}`",
            f"- Records with overlapping spans: `{audit['overlapping_span_records']}`",
            f"- Empty span texts: `{audit['empty_span_text_count']}`",
            f"- Character offset mismatches: `{audit['offset_mismatch_count']}`",
            f"- Substring mismatches (not found in answer): `{audit['substring_mismatch_count']}`",
            f"- Label/span inconsistencies: `{audit['label_span_inconsistency_count']}`",
            "",
        ]
    )

    if report["token_lengths"]:
        lines.extend(
            [
                "## Token Length Distribution (Context + Question + Answer)",
                "",
                "| Tokenizer | Min | Mean | p50 | p90 | p95 | p99 | Max | > Threshold |",
                "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for model_id, stats in report["token_lengths"].items():
            lines.append(
                f"| `{model_id}` | {stats['min']} | {stats['mean']} | {stats['p50']} | "
                f"{stats['p90']} | {stats['p95']} | {stats['p99']} | {stats['max']} | "
                f"{stats['over_threshold_count']} ({stats['over_threshold_pct']}%) |"
            )
        lines.append("")

    return "\n".join(lines)


def run_eda(cfg: DataPipelineConfig, skip_tokenizers: bool = False) -> dict[str, Any]:
    """Run EDA on processed RAGTruth splits and write JSON and Markdown reports."""
    processed_dir = resolve_path(cfg.paths.processed_dir)
    train_records = read_jsonl(processed_dir / "train.jsonl")
    val_records = read_jsonl(processed_dir / "val.jsonl")
    test_records = read_jsonl(processed_dir / "test.jsonl")

    assert_no_source_leakage(train_records, val_records, test_records)
    all_records = train_records + val_records + test_records

    summary_path = processed_dir / "split_summary.json"
    build_stats = None
    if summary_path.exists():
        build_stats = json.loads(summary_path.read_text(encoding="utf-8")).get("build_stats")

    token_lengths: dict[str, dict[str, Any]] = {}
    if not skip_tokenizers and cfg.eda.tokenizer_models:
        token_lengths = compute_token_length_stats(
            records=all_records,
            tokenizer_models=cfg.eda.tokenizer_models,
            threshold=cfg.eda.max_token_threshold,
        )

    report: dict[str, Any] = {
        "build_stats": build_stats,
        "source_leakage_detected": False,
        "overall": summarize_split(all_records),
        "splits": {
            "train": summarize_split(train_records),
            "val": summarize_split(val_records),
            "test": summarize_split(test_records),
        },
        "error_type_counts": compute_error_type_counts(all_records),
        "annotation_audit": audit_annotations(all_records),
        "token_lengths": token_lengths,
    }

    json_path = processed_dir / "eda_report.json"
    md_path = processed_dir / "eda_report.md"
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown_report(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on processed RAGTruth splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_DATA_CONFIG_PATH,
        help="Path to data YAML configuration.",
    )
    parser.add_argument(
        "--skip-tokenizers",
        action="store_true",
        help="Skip Hugging Face tokenizer length analysis.",
    )
    args = parser.parse_args()

    cfg = load_data_config(args.config)
    report = run_eda(cfg, skip_tokenizers=args.skip_tokenizers)
    print(render_markdown_report(report))


if __name__ == "__main__":
    main()
