"""Pattern framework: metadata for the UI and a shared answer synthesizer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable

from .. import llm
from ..trace import Tracer


@dataclass
class Stage:
    """A box in the pipeline diagram. ``kind`` picks its colour and icon:
    input, llm, graph, vector, logic, output."""

    id: str
    label: str
    kind: str
    desc: str = ""


@dataclass
class Knob:
    """A setting the user can change in the UI to play with the pattern."""

    key: str
    label: str
    type: str  # bool | int | select
    default: Any
    help: str = ""
    min: int | None = None
    max: int | None = None
    options: list[dict[str, str]] | None = None


@dataclass
class Sample:
    question: str
    kind: str  # strength | weakness
    why: str


@dataclass
class PatternInfo:
    id: str
    number: int | None
    name: str
    tagline: str
    summary: str
    columns: list[list[Stage]]
    how_it_works: list[dict[str, str]]
    pros: list[dict[str, str]]
    cons: list[dict[str, str]]
    when_to_use: str
    samples: list[Sample]
    knobs: list[Knob] = field(default_factory=list)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def defaults(self) -> dict[str, Any]:
        return {k.key: k.default for k in self.knobs}


Runner = Callable[[str, dict[str, Any], Tracer], Awaitable[None]]


@dataclass
class Pattern:
    info: PatternInfo
    run: Runner


SYNTHESIS_SYSTEM = """You answer questions about the history of computing and AI, especially Turing Award laureates, \
using ONLY the context provided by a retrieval pipeline.

- Ground every claim in the context. Cite document chunks as [1], [2] and say "(graph)" for facts taken from the \
knowledge-graph relationships.
- If the context does not contain the answer, say so plainly and state what is missing. Do not use outside knowledge.
- Be concise: a short paragraph or a few bullet points. Use Markdown."""


async def synthesize(
    question: str,
    *,
    chunk_context: str = "",
    graph_context: str = "",
    extra: str = "",
) -> str:
    """Final answer generation (the article's 4th pillar), streamed to the UI."""
    sections = []
    if chunk_context:
        sections.append(f"## Context from documents (vector search)\n{chunk_context}")
    if graph_context:
        sections.append(f"## Context from the knowledge graph\n{graph_context}")
    if extra:
        sections.append(extra)
    if not sections:
        sections.append("## Context\n(nothing was retrieved)")
    prompt = "\n\n".join(sections) + f"\n\n## Question\n{question}"
    return await llm.stream_answer(prompt, system=SYNTHESIS_SYSTEM, role="main")


def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)
