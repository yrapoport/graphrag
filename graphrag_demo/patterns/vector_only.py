"""Baseline: plain vector RAG (no graph). One of the Adaptive Router's routes."""

from __future__ import annotations

from typing import Any

from ..retrieval import chunks_context, chunks_detail, vector_search
from ..trace import Tracer
from .base import Knob, Pattern, PatternInfo, Sample, Stage, approx_tokens, synthesize

INFO = PatternInfo(
    id="vector",
    number=None,
    name="Baseline: Vector-Only RAG",
    tagline="Embed the question, fetch the top-K similar chunks, answer.",
    summary=(
        "Standard RAG, for comparison. It sees a flat world of text chunks: great for explicit, localized "
        "questions, weak at multi-hop reasoning and aggregation."
    ),
    columns=[
        [Stage("query", "Question", "input")],
        [Stage("vector", "Vector search", "vector", "Top-K chunks by cosine similarity")],
        [Stage("synthesis", "LLM synthesis", "llm", "Answer from retrieved chunks")],
        [Stage("answer", "Answer", "output")],
    ],
    how_it_works=[
        {"title": "Embed", "text": "The question is embedded with the same local model as the document chunks."},
        {"title": "Retrieve", "text": "The vector index returns the top-K most similar chunks."},
        {"title": "Generate", "text": "Claude answers using only those chunks."},
    ],
    pros=[{"title": "Simple and fast", "text": "One index lookup and one LLM call."}],
    cons=[{"title": "Flat world", "text": "Misses explicit relationships between entities and cannot count."}],
    when_to_use="Simple explanations, summaries and definitions.",
    samples=[
        Sample("What is backpropagation?", "strength", "A definition lives in a single chunk."),
        Sample("How many Turing laureates worked at Bell Labs?", "weakness",
               "Needs counting across documents. The best chunk only says 'five Turing Awards were given for work "
               "done at Bell Labs', which is not the same thing. Try it with Text-to-Cypher."),
    ],
    knobs=[Knob("top_k", "Top-K chunks", "int", 6, "How many chunks to retrieve", 1, 15)],
)


async def run(question: str, settings: dict[str, Any], tracer: Tracer) -> None:
    async with tracer.step("vector", "Vector search") as step:
        chunks = await vector_search(question, k=int(settings["top_k"]))
        step.summary = f"{len(chunks)} chunks"
        step.add("chunks", chunks_detail(chunks))
    async with tracer.step("synthesis", "LLM synthesis") as step:
        context = chunks_context(chunks)
        step.add("text", f"~{approx_tokens(context)} context tokens from {len(chunks)} chunks", "Context size")
        await synthesize(question, chunk_context=context)


PATTERN = Pattern(INFO, run)
