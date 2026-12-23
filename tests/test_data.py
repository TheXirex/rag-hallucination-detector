"""Unit tests for RAGTruth data configuration, preprocessing, splitting, and EDA."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.data.config import load_data_config
from src.data.eda import (
    audit_annotations,
    compute_error_type_counts,
    has_overlapping_spans,
    summarize_lengths,
)
from src.data.preprocess import (
    assert_no_source_leakage,
    build_records,
    extract_context_and_question,
    normalize_spans,
    split_train_val_test,
)
from src.data.schemas import AnnotatedSpan, RAGTruthRecord


def test_load_default_data_config() -> None:
    cfg = load_data_config()

    assert cfg.preprocessing.filter_quality == "good"
    assert cfg.preprocessing.val_ratio == pytest.approx(0.1)
    assert cfg.eda.max_token_threshold == 4096
    assert len(cfg.eda.tokenizer_models) >= 1


def test_extract_context_and_question_all_task_types() -> None:
    qa_ctx, qa_q = extract_context_and_question(
        {
            "task_type": "QA",
            "source_info": {
                "question": "What is the capital?",
                "passages": ["Paris is in France."],
            },
        }
    )
    assert qa_ctx == "Paris is in France."
    assert qa_q == "What is the capital?"

    sum_ctx, sum_q = extract_context_and_question(
        {"task_type": "Summary", "source_info": "Long article text."}
    )
    assert sum_ctx == "Long article text."
    assert "Summarize" in sum_q

    d2t_ctx, d2t_q = extract_context_and_question(
        {"task_type": "Data2txt", "source_info": {"name": "Cafe", "stars": 4.5}}
    )
    assert json.loads(d2t_ctx) == {"name": "Cafe", "stars": 4.5}
    assert "structured data" in d2t_q


def test_normalize_spans_and_unknown_label() -> None:
    spans = normalize_spans(
        [
            {"text": "extra info", "start": 12, "end": 22, "label_type": "Subtle Baseless Info"},
            {"text": "wrong fact", "start": 0, "end": 10, "label_type": "Evident Conflict"},
        ]
    )
    assert [s.start for s in spans] == [0, 12]
    assert spans[0].error_type == "evident_conflict"
    assert spans[1].error_type == "subtle_baseless"

    with pytest.raises(ValueError, match="Unknown RAGTruth label_type"):
        normalize_spans([{"text": "x", "start": 0, "end": 1, "label_type": "Invalid"}])


def _make_synthetic_dataset() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    sources: list[dict[str, Any]] = []
    responses: list[dict[str, Any]] = []
    resp_id = 0

    for idx in range(24):
        source_id = f"src_{idx}"
        task_type = ["QA", "Summary", "Data2txt"][idx % 3]
        orig_split = "test" if idx >= 20 else "train"

        if task_type == "QA":
            src_info: Any = {"question": f"Q{idx}?", "passages": f"Passage {idx}"}
        elif task_type == "Summary":
            src_info = f"Article {idx}"
        else:
            src_info = {"name": f"Biz {idx}"}

        sources.append(
            {
                "source_id": source_id,
                "task_type": task_type,
                "source": "synthetic",
                "source_info": src_info,
            }
        )

        for variant in range(2):
            resp_id += 1
            is_hal = (idx + variant) % 2 == 0
            answer = f"Answer text for {source_id} variant {variant}."
            labels = (
                [
                    {
                        "text": "Answer text",
                        "start": 0,
                        "end": 11,
                        "label_type": "Evident Conflict",
                    }
                ]
                if is_hal
                else []
            )
            responses.append(
                {
                    "id": str(resp_id),
                    "source_id": source_id,
                    "model": "model-a",
                    "split": orig_split,
                    "quality": "good",
                    "response": answer,
                    "labels": labels,
                }
            )

    responses.append(
        {
            "id": "9999",
            "source_id": "src_0",
            "model": "model-a",
            "split": "train",
            "quality": "truncated",
            "response": "Cut off...",
            "labels": [],
        }
    )
    return responses, sources


def test_build_and_leakage_free_split() -> None:
    responses, sources = _make_synthetic_dataset()
    records, stats = build_records(responses, sources, filter_quality="good")

    assert stats["dropped_quality_count"] == 1
    assert stats["kept_record_count"] == 48

    train, val, test = split_train_val_test(records, val_ratio=0.2, random_seed=42)
    assert len(test) == 8
    assert len(train) + len(val) == 40
    assert len(val) > 0

    assert_no_source_leakage(train, val, test)


def test_assert_no_source_leakage_raises_on_overlap() -> None:
    rec = RAGTruthRecord(
        id="1",
        source_id="shared_1",
        task_type="QA",
        source_dataset="synthetic",
        model="model-a",
        original_split="train",
        context="Paris is the capital of France.",
        question="What is the capital of France?",
        answer="Paris.",
        is_hallucinated=False,
        spans=[],
    )
    with pytest.raises(ValueError, match="Detected source_id leakage"):
        assert_no_source_leakage([rec], [rec], [])


def test_eda_annotation_audit_and_lengths() -> None:
    s1 = AnnotatedSpan(text="hello", error_type="evident_conflict", start=0, end=5)
    s2 = AnnotatedSpan(text="lo wo", error_type="subtle_conflict", start=4, end=9)
    s3 = AnnotatedSpan(text="world", error_type="subtle_conflict", start=5, end=10)
    assert has_overlapping_spans([s1, s2])
    assert not has_overlapping_spans([s1, s3])

    records = [
        RAGTruthRecord(
            id="1",
            source_id="s1",
            task_type="QA",
            source_dataset="synthetic",
            model="m1",
            original_split="train",
            context="Paris is in France.",
            question="Where is Paris?",
            answer="Paris is the capital of Germany.",
            is_hallucinated=True,
            spans=[
                AnnotatedSpan(text="of Germany", start=21, end=31, error_type="subtle_conflict"),
                AnnotatedSpan(text="Germany", start=24, end=31, error_type="evident_conflict"),
            ],
        ),
        RAGTruthRecord(
            id="2",
            source_id="s2",
            task_type="QA",
            source_dataset="synthetic",
            model="m1",
            original_split="train",
            context="Clean context.",
            question="Question?",
            answer="Clean answer.",
            is_hallucinated=True,
            spans=[
                AnnotatedSpan(text="not present", start=0, end=5, error_type="evident_baseless")
            ],
        ),
    ]

    audit = audit_annotations(records)
    assert audit["total_spans"] == 3
    assert audit["overlapping_span_records"] == 1
    assert audit["offset_mismatch_count"] == 1
    assert audit["substring_mismatch_count"] == 1
    assert audit["label_span_inconsistency_count"] == 0

    counts = compute_error_type_counts(records)
    assert counts == {
        "evident_baseless": 1,
        "evident_conflict": 1,
        "subtle_conflict": 1,
    }

    len_stats = summarize_lengths([100, 200, 5000], threshold=4096)
    assert len_stats["over_threshold_count"] == 1
    assert len_stats["max"] == 5000
