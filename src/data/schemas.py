"""Pydantic schemas for dataset records and structured detector outputs."""

from __future__ import annotations

import json
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SpanErrorType = Literal[
    "evident_conflict",
    "subtle_conflict",
    "evident_baseless",
    "subtle_baseless",
]

SPAN_ERROR_TYPES: tuple[SpanErrorType, ...] = (
    "evident_conflict",
    "subtle_conflict",
    "evident_baseless",
    "subtle_baseless",
)

TaskType = Literal["QA", "Summary", "Data2txt"]
OriginalSplit = Literal["train", "test"]


class HallucinationSpan(BaseModel):
    """Unsupported or contradicted substring extracted from the answer."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        ...,
        min_length=1,
        description="Exact substring copied verbatim from the answer.",
    )
    error_type: SpanErrorType

    @field_validator("text")
    @classmethod
    def validate_non_whitespace(cls, value: str) -> str:
        if not value.strip():
            msg = "Span text must not be empty or whitespace-only"
            raise ValueError(msg)
        return value


class VerificationResult(BaseModel):
    """Structured verification output returned by the hallucination detector."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"required": ["is_hallucinated", "spans"]},
    )

    is_hallucinated: bool
    spans: list[HallucinationSpan] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_consistency(self) -> VerificationResult:
        has_spans = len(self.spans) > 0
        if self.is_hallucinated and not has_spans:
            msg = "is_hallucinated is True, so spans must contain at least one span"
            raise ValueError(msg)
        if not self.is_hallucinated and has_spans:
            msg = "is_hallucinated is False, so spans must be empty"
            raise ValueError(msg)
        return self

    def to_compact_json(self) -> str:
        """Serialize verdict to compact deterministic JSON to minimize output tokens."""
        return json.dumps(self.model_dump(), ensure_ascii=False, separators=(",", ":"))


class AnnotatedSpan(HallucinationSpan):
    """Ground-truth hallucination span with character offsets in the answer."""

    start: int = Field(..., ge=0)
    end: int = Field(..., gt=0)

    @model_validator(mode="after")
    def validate_offsets(self) -> AnnotatedSpan:
        if self.end <= self.start:
            msg = f"Span end ({self.end}) must be greater than start ({self.start})"
            raise ValueError(msg)
        return self

    def to_output_span(self) -> HallucinationSpan:
        """Project ground-truth annotated span onto the detector output schema."""
        return HallucinationSpan(text=self.text, error_type=self.error_type)


class RAGTruthRecord(BaseModel):
    """Canonical processed RAGTruth sample shared across evaluation and training."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., min_length=1)
    source_id: str = Field(..., min_length=1)
    task_type: TaskType
    source_dataset: str
    model: str
    original_split: OriginalSplit
    context: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    is_hallucinated: bool
    spans: list[AnnotatedSpan] = Field(default_factory=list)

    @field_validator("context", "question", "answer")
    @classmethod
    def validate_non_blank_text(cls, value: str) -> str:
        if not value.strip():
            msg = "Record text fields must not be whitespace-only"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def validate_record_consistency(self) -> RAGTruthRecord:
        has_spans = len(self.spans) > 0
        if self.is_hallucinated != has_spans:
            msg = (
                f"Record {self.id}: is_hallucinated={self.is_hallucinated} "
                f"is inconsistent with {len(self.spans)} spans"
            )
            raise ValueError(msg)
        return self

    def to_verification_result(self) -> VerificationResult:
        """Build the ground-truth VerificationResult target for this record."""
        return VerificationResult(
            is_hallucinated=self.is_hallucinated,
            spans=[span.to_output_span() for span in self.spans],
        )
