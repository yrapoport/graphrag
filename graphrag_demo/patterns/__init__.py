"""Registry of GraphRAG patterns, in the order the article presents them."""

from __future__ import annotations

from typing import Any

from . import agentic, graph_first, parallel_hybrid, router, text2cypher, vector_first, vector_only
from .base import Pattern

PATTERNS: dict[str, Pattern] = {
    p.info.id: p
    for p in (
        text2cypher.PATTERN,
        parallel_hybrid.PATTERN,
        graph_first.PATTERN,
        vector_first.PATTERN,
        router.PATTERN,
        agentic.PATTERN,
        vector_only.PATTERN,  # baseline for comparison
    )
}


def clean_settings(pattern: Pattern, raw: dict[str, Any] | None) -> dict[str, Any]:
    """Merge user settings with defaults and coerce/clamp them to each knob's type."""
    raw = raw or {}
    settings: dict[str, Any] = {}
    for knob in pattern.info.knobs:
        value = raw.get(knob.key, knob.default)
        try:
            if knob.type == "bool":
                value = bool(value)
            elif knob.type == "int":
                value = int(value)
                if knob.min is not None:
                    value = max(knob.min, value)
                if knob.max is not None:
                    value = min(knob.max, value)
            elif knob.type == "select":
                allowed = {o["value"] for o in knob.options or []}
                value = value if value in allowed else knob.default
        except (TypeError, ValueError):
            value = knob.default
        settings[knob.key] = value
    return settings
