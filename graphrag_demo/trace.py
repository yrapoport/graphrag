"""Pipeline tracing and telemetry.

Every pattern reports what it does through a :class:`Tracer`. The tracer turns
pipeline steps into events that the web UI renders live: which stage of the
pipeline diagram is active, the Cypher that ran, the chunks that were
retrieved, how many tokens each LLM call used and how long it took.

This is the "custom telemetry" best practice from the article (Challenge 4):
when a GraphRAG answer is wrong we want to know *which* step failed.
"""

from __future__ import annotations

import asyncio
import contextvars
import itertools
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

_current_step: contextvars.ContextVar["Step | None"] = contextvars.ContextVar("current_step", default=None)
_ids = itertools.count(1)


@dataclass
class Step:
    id: str
    stage: str
    title: str
    started: float = field(default_factory=time.perf_counter)
    duration_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    llm_calls: int = 0
    status: str = "running"
    summary: str = ""
    details: list[dict[str, Any]] = field(default_factory=list)

    def add(self, kind: str, data: Any, title: str | None = None) -> None:
        """Attach a detail to the step. ``kind`` tells the UI how to render it:
        text, json, cypher, chunks, triples, route, prompt, error, scratchpad."""
        self.details.append({"kind": kind, "title": title, "data": data})

    def to_event(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "stage": self.stage,
            "title": self.title,
            "status": self.status,
            "summary": self.summary,
            "duration_ms": round(self.duration_ms, 1),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "llm_calls": self.llm_calls,
            "details": self.details,
        }


class Tracer:
    """Collects steps and pushes UI events onto an asyncio queue."""

    def __init__(self, queue: asyncio.Queue | None = None, stage_prefix: str = "") -> None:
        self.queue = queue
        self.stage_prefix = stage_prefix
        self.started = time.perf_counter()
        self.steps: list[Step] = []
        self.tokens_in = 0
        self.tokens_out = 0
        self.llm_calls = 0
        self.answer_parts: list[str] = []
        # When a pattern runs inside another one (the Adaptive Router), all of its
        # steps are shown on one stage of the outer pattern's diagram.
        self.stage_alias: str | None = None
        self.title_prefix: str = ""

    # ------------------------------------------------------------------ events
    async def emit(self, event: str, **data: Any) -> None:
        if self.queue is not None:
            await self.queue.put({"event": event, **data})

    @asynccontextmanager
    async def step(self, stage: str, title: str) -> AsyncIterator[Step]:
        step = Step(
            id=f"s{next(_ids)}",
            stage=self.stage_alias or self.stage_prefix + stage,
            title=self.title_prefix + title,
        )
        self.steps.append(step)
        await self.emit("step", **step.to_event())
        token = _current_step.set(step)
        try:
            yield step
            step.status = "done"
        except Exception as exc:  # surface the failure in the trace, then re-raise
            step.status = "error"
            step.add("error", f"{type(exc).__name__}: {exc}")
            raise
        finally:
            _current_step.reset(token)
            step.duration_ms = (time.perf_counter() - step.started) * 1000
            await self.emit("step", **step.to_event())

    async def graph(self, nodes: list[dict], edges: list[dict], focus: list[str] | None = None) -> None:
        """Send a (sub)graph to the graph panel. ``focus`` lists node ids to highlight."""
        if nodes or edges:
            await self.emit("graph", nodes=nodes, edges=edges, focus=focus or [])

    async def answer_delta(self, text: str) -> None:
        self.answer_parts.append(text)
        await self.emit("answer_delta", text=text)

    async def answer_reset(self) -> None:
        """Discard streamed text that turned out not to be the final answer
        (the agent sometimes writes text before deciding to call another tool)."""
        self.answer_parts.clear()
        await self.emit("answer_reset")

    @property
    def answer(self) -> str:
        return "".join(self.answer_parts)

    # --------------------------------------------------------------- telemetry
    def record_usage(self, tokens_in: int, tokens_out: int) -> None:
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out
        self.llm_calls += 1
        step = _current_step.get()
        if step is not None:
            step.tokens_in += tokens_in
            step.tokens_out += tokens_out
            step.llm_calls += 1

    def totals(self) -> dict[str, Any]:
        return {
            "duration_ms": round((time.perf_counter() - self.started) * 1000, 1),
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "llm_calls": self.llm_calls,
            "steps": len(self.steps),
        }


_current_tracer: contextvars.ContextVar[Tracer | None] = contextvars.ContextVar("current_tracer", default=None)


def set_tracer(tracer: Tracer) -> contextvars.Token:
    return _current_tracer.set(tracer)


def current_tracer() -> Tracer | None:
    return _current_tracer.get()
