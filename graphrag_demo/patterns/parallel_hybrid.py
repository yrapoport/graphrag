"""Pattern 2: Parallel Hybrid RAG (Vector + Graph).

Vector search and graph retrieval run concurrently. Their results (text chunks
plus graph relationships) are concatenated into one prompt.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ..retrieval import (
    chunks_context, chunks_detail, ego_graph, extract_mentions, graph_context, resolve_entities, triples,
    vector_search,
)
from ..trace import Tracer
from .base import Knob, Pattern, PatternInfo, Sample, Stage, approx_tokens, synthesize

SPACER = Stage("", "", "spacer")

INFO = PatternInfo(
    id="parallel_hybrid",
    number=2,
    name="Parallel Hybrid RAG (Vector + Graph)",
    tagline="Query both stores at the same time and let the LLM combine them.",
    summary=(
        "Vector databases excel at semantic matching of text; graph databases at deterministic relationships. "
        "Here every question goes to both at once, and the combined context is injected into the LLM."
    ),
    columns=[
        [Stage("query", "Question", "input")],
        [Stage("vector", "Vector stream", "vector", "Embed the query, retrieve the top-K chunks"),
         Stage("extract", "Entity extraction", "llm", "Fast model pulls entity names out of the question")],
        [SPACER,
         Stage("match", "Entry nodes", "graph", "Strict Cypher match, then Semantic Graph Search as a fallback")],
        [SPACER,
         Stage("ego", "Ego graphs", "graph", "1-hop or 2-hop neighbourhood of the entry nodes")],
        [Stage("assemble", "Context assembly", "logic", "Chunks + graph triples in one prompt")],
        [Stage("synthesis", "LLM synthesis", "llm")],
        [Stage("answer", "Answer", "output")],
    ],
    how_it_works=[
        {"title": "Dual ingestion", "text": "Documents are chunked and embedded into the vector index, and also passed "
                                            "through extraction to populate the graph. Graph elements keep a "
                                            "source_document_ids property for citations and safe deletion."},
        {"title": "Vector stream", "text": "The query is embedded and the top-K similar chunks are retrieved."},
        {"title": "Graph stream", "text": "Entities are extracted from the query. A strict match finds entry nodes; if "
                                          "it fails, Semantic Graph Search over node embeddings takes over. Their "
                                          "1-hop or 2-hop ego graphs are extracted."},
        {"title": "Context assembly", "text": "Text chunks and graph relationships are concatenated into one prompt."},
    ],
    pros=[
        {"title": "High recall", "text": "Nuance hidden in a paragraph is caught by vector search; facts that connect "
                                         "two entities are caught by the graph."},
        {"title": "Low latency", "text": "Both searches run concurrently, so retrieval takes as long as the slower one, "
                                         "not the sum of both."},
    ],
    cons=[
        {"title": "Token heavy", "text": "A lot of context goes into the LLM: higher cost, and granular facts can get lost."},
        {"title": "Redundancy", "text": "Often one source alone would have been enough. Watch the context size in the trace."},
    ],
    when_to_use="The safe default for generalized enterprise search, when you cannot predict whether a question "
                "needs relational facts, broad text, or both.",
    samples=[
        Sample("What is Yoshua Bengio known for, and where has he worked?", "strength",
               "Mix of narrative (text) and facts (graph)."),
        Sample("How are Geoffrey Hinton and Yann LeCun connected?", "strength", "Graph relationships plus context."),
        Sample("Which awards did Whitfield Diffie receive and what was his key contribution?", "strength",
               "Award list from the graph, contribution from text. With 'Vector only' the answer finds about 3 "
               "awards instead of about 10."),
        Sample("What is a convolutional neural network?", "weakness",
               "Vector search alone would do. The graph stream adds an extra LLM call and roughly 60% more prompt "
               "tokens for the same answer (compare with 'Vector only')."),
    ],
    knobs=[
        Knob("streams", "Retrieval streams", "select", "both", "Turn one stream off to see what the other contributes",
             options=[{"value": "both", "label": "Vector + Graph"}, {"value": "vector", "label": "Vector only"},
                      {"value": "graph", "label": "Graph only"}]),
        Knob("top_k", "Top-K chunks", "int", 5, "Chunks from the vector stream", 1, 12),
        Knob("hops", "Graph hops", "int", 1, "Ego-graph depth around entry nodes", 1, 2),
        Knob("max_edges", "Max graph edges", "int", 50, "Cap on relationships put into the prompt", 10, 150),
        Knob("semantic_fallback", "Semantic Graph Search fallback", "bool", True,
             "Use node embeddings when the strict name match fails"),
    ],
)


async def _vector_stream(question: str, settings: dict[str, Any], tracer: Tracer) -> list[dict]:
    async with tracer.step("vector", "Vector stream: top-K chunks") as step:
        chunks = await vector_search(question, k=int(settings["top_k"]))
        step.summary = f"{len(chunks)} chunks"
        step.add("chunks", chunks_detail(chunks))
        return chunks


async def _graph_stream(question: str, settings: dict[str, Any], tracer: Tracer) -> tuple[list, list, list]:
    async with tracer.step("extract", "Graph stream: entity extraction") as step:
        mentions = await extract_mentions(question)
        step.add("json", [m.model_dump() for m in mentions], "Entities in the question")
        step.summary = ", ".join(m.name for m in mentions) or "none"
    async with tracer.step("match", "Graph stream: entry nodes") as step:
        matched, log = await resolve_entities(mentions, semantic_fallback=settings["semantic_fallback"])
        step.add("json", log, "Strict match, then semantic fallback")
        step.summary = f"{len(matched)} entry nodes"
    async with tracer.step("ego", "Graph stream: ego graphs") as step:
        ids = [n["id"] for n in matched]
        nodes, edges = await ego_graph(ids, hops=int(settings["hops"]), max_edges=int(settings["max_edges"]))
        step.summary = f"{len(nodes)} nodes, {len(edges)} edges"
        step.add("triples", triples(nodes, edges))
        await tracer.graph(nodes, edges, focus=ids)
    return nodes, edges, ids


async def run(question: str, settings: dict[str, Any], tracer: Tracer) -> None:
    use_vector = settings["streams"] in ("both", "vector")
    use_graph = settings["streams"] in ("both", "graph")
    tasks = []
    if use_vector:
        tasks.append(_vector_stream(question, settings, tracer))
    if use_graph:
        tasks.append(_graph_stream(question, settings, tracer))
    results = await asyncio.gather(*tasks)  # concurrent: latency = the slower stream

    chunks = results[0] if use_vector else []
    nodes, edges, _ = results[-1] if use_graph else ([], [], [])

    async with tracer.step("assemble", "Context assembly") as step:
        chunk_text = chunks_context(chunks) if chunks else ""
        graph_text = graph_context(nodes, edges) if edges or nodes else ""
        step.add("json", {
            "vector_context_tokens": approx_tokens(chunk_text) if chunk_text else 0,
            "graph_context_tokens": approx_tokens(graph_text) if graph_text else 0,
            "chunks": len(chunks), "relationships": len(edges),
        }, "Context size (approx. tokens)")
        step.summary = f"~{approx_tokens(chunk_text + graph_text)} context tokens"
    async with tracer.step("synthesis", "LLM synthesis"):
        await synthesize(question, chunk_context=chunk_text, graph_context=graph_text)


PATTERN = Pattern(INFO, run)
