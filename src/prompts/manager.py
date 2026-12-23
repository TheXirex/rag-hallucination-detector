"""Jinja2-backed PromptManager for versioned prompt rendering and chat formatting."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final, Literal, TypedDict

from jinja2 import Environment, FileSystemLoader, StrictUndefined
from pydantic import BaseModel, ConfigDict, Field

from src.data.schemas import RAGTruthRecord, VerificationResult

DEFAULT_TEMPLATES_DIR: Final[Path] = Path(__file__).resolve().parent / "templates"
DEFAULT_SYSTEM_TEMPLATE: Final[str] = "system.j2"
DEFAULT_USER_TEMPLATE: Final[str] = "user.j2"

_RESERVED_TAG_RE: Final[re.Pattern[str]] = re.compile(
    r"</?(?:context|question|answer)\b[^>]*>",
    re.IGNORECASE,
)


class ChatMessage(TypedDict):
    """Standard role/content chat message compatible with HF chat templates and LLM APIs."""

    role: Literal["system", "user", "assistant"]
    content: str


class FewShotExample(BaseModel):
    """In-context demonstration pair for few-shot hallucination verification."""

    model_config = ConfigDict(extra="forbid")

    context: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    result: VerificationResult

    @classmethod
    def from_record(cls, record: RAGTruthRecord) -> FewShotExample:
        """Create a few-shot example directly from a processed RAGTruth record."""
        return cls(
            context=record.context,
            question=record.question,
            answer=record.answer,
            result=record.to_verification_result(),
        )


def escape_reserved_xml_tags(text: str) -> str:
    """Escape reserved prompt delimiter tags to prevent XML delimiter breakout."""
    return _RESERVED_TAG_RE.sub(
        lambda match: match.group(0).replace("<", "&lt;").replace(">", "&gt;"),
        text,
    )


def _normalize_newlines(text: str) -> str:
    """Normalize CRLF/CR line endings to LF for cross-platform determinism."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


class PromptManager:
    """Manage, fingerprint, and render Jinja2 prompt templates into LLM messages."""

    def __init__(
        self,
        templates_dir: Path = DEFAULT_TEMPLATES_DIR,
        *,
        system_template: str = DEFAULT_SYSTEM_TEMPLATE,
        user_template: str = DEFAULT_USER_TEMPLATE,
    ) -> None:
        if not templates_dir.is_dir():
            msg = f"Prompt templates directory not found: {templates_dir}"
            raise FileNotFoundError(msg)

        self._templates_dir = templates_dir.resolve()
        self._system_template = system_template
        self._user_template = user_template

        self._env = Environment(
            loader=FileSystemLoader(str(self._templates_dir), encoding="utf-8"),
            undefined=StrictUndefined,
            autoescape=False,
            trim_blocks=True,
            lstrip_blocks=True,
            keep_trailing_newline=False,
            newline_sequence="\n",
        )
        self._env.filters["escape_reserved_tags"] = escape_reserved_xml_tags

        # Fail fast if configured default templates do not exist.
        self._env.get_template(self._system_template)
        self._env.get_template(self._user_template)

    @property
    def templates_dir(self) -> Path:
        """Directory containing Jinja2 template files."""
        return self._templates_dir

    @property
    def system_template(self) -> str:
        """Active system prompt template filename."""
        return self._system_template

    @property
    def user_template(self) -> str:
        """Active user prompt template filename."""
        return self._user_template

    def list_templates(self) -> list[str]:
        """Return sorted list of available .j2 template names."""
        return sorted(self._env.list_templates(extensions=["j2"]))

    def get_template_source(self, template_name: str) -> str:
        """Return normalized UTF-8 source text of a template file."""
        loader = self._env.loader
        if loader is None:
            msg = "Jinja2 loader is not configured"
            raise RuntimeError(msg)
        source, _, _ = loader.get_source(self._env, template_name)
        return _normalize_newlines(source)

    @property
    def fingerprint(self) -> str:
        """Compute deterministic 12-char SHA-256 digest of active system and user templates."""
        sys_src = self.get_template_source(self._system_template).strip()
        usr_src = self.get_template_source(self._user_template).strip()
        payload = (
            f"system:{self._system_template}\n{sys_src}\nuser:{self._user_template}\n{usr_src}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def metadata(self) -> dict[str, str]:
        """Return tracking metadata ready for MLflow parameter logging."""
        return {
            "system_template": self._system_template,
            "user_template": self._user_template,
            "prompt_fingerprint": self.fingerprint,
        }

    def render(self, template_name: str, **context: Any) -> str:
        """Render an arbitrary template by name with strict undefined variable checking."""
        template = self._env.get_template(template_name)
        rendered = template.render(**context)
        return _normalize_newlines(rendered).strip()

    def render_system(self, **context: Any) -> str:
        """Render the configured system prompt template."""
        return self.render(self._system_template, **context)

    def render_user(self, context: str, question: str, answer: str) -> str:
        """Render the configured user prompt template with sanitized XML delimiters."""
        return self.render(
            self._user_template,
            context=context,
            question=question,
            answer=answer,
        )

    def render_record_user(self, record: RAGTruthRecord) -> str:
        """Render the user prompt for a processed RAGTruthRecord."""
        return self.render_user(
            context=record.context,
            question=record.question,
            answer=record.answer,
        )

    @staticmethod
    def format_target_json(result: VerificationResult) -> str:
        """Serialize a VerificationResult into compact deterministic JSON."""
        return result.to_compact_json()

    @staticmethod
    def format_record_target_json(record: RAGTruthRecord) -> str:
        """Serialize a RAGTruthRecord's ground-truth verdict into compact JSON."""
        return record.to_verification_result().to_compact_json()

    def build_messages(
        self,
        context: str,
        question: str,
        answer: str,
        *,
        few_shot_examples: Sequence[FewShotExample] | None = None,
        target: VerificationResult | None = None,
        system_context: Mapping[str, Any] | None = None,
    ) -> list[ChatMessage]:
        """Construct zero-shot, few-shot, or SFT chat message sequences."""
        sys_kwargs = dict(system_context) if system_context is not None else {}
        messages: list[ChatMessage] = [
            {"role": "system", "content": self.render_system(**sys_kwargs)}
        ]

        if few_shot_examples:
            for example in few_shot_examples:
                messages.append(
                    {
                        "role": "user",
                        "content": self.render_user(
                            context=example.context,
                            question=example.question,
                            answer=example.answer,
                        ),
                    }
                )
                messages.append(
                    {
                        "role": "assistant",
                        "content": self.format_target_json(example.result),
                    }
                )

        messages.append(
            {
                "role": "user",
                "content": self.render_user(
                    context=context,
                    question=question,
                    answer=answer,
                ),
            }
        )

        if target is not None:
            messages.append(
                {
                    "role": "assistant",
                    "content": self.format_target_json(target),
                }
            )

        return messages

    def build_sft_messages(self, record: RAGTruthRecord) -> list[ChatMessage]:
        """Construct a single-turn supervised fine-tuning message list from a record."""
        return self.build_messages(
            context=record.context,
            question=record.question,
            answer=record.answer,
            target=record.to_verification_result(),
        )

    def render_sft_sequence_text(self, record: RAGTruthRecord) -> str:
        """Render system prompt, user prompt, and target JSON for token estimation."""
        sft_messages = self.build_sft_messages(record)
        return "\n".join(msg["content"] for msg in sft_messages)
