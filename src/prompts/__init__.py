"""Prompt management package powered by Jinja2 templates."""

from src.prompts.manager import (
    DEFAULT_SYSTEM_TEMPLATE,
    DEFAULT_TEMPLATES_DIR,
    DEFAULT_USER_TEMPLATE,
    ChatMessage,
    FewShotExample,
    PromptManager,
    escape_reserved_xml_tags,
)

__all__ = [
    "ChatMessage",
    "DEFAULT_SYSTEM_TEMPLATE",
    "DEFAULT_TEMPLATES_DIR",
    "DEFAULT_USER_TEMPLATE",
    "FewShotExample",
    "PromptManager",
    "escape_reserved_xml_tags",
]
