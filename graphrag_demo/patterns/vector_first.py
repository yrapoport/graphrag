"""Pattern 4: Sequential Hybrid (Vector-First).

Cast a wide semantic net first, then use the graph to sharpen the context:
entities found in the retrieved chunks become seed nodes for a graph
expansion that pulls in multi-hop context the chunks did not contain.
"""

from __future__ import annotations

from typing import Any

from ..retrieval import (
    chunks_context, chunks_detail, ego_graph, extract_mentions, graph_context, resolve_entities, triples,
    vector_search,
)
from ..trace import Tracer
from .base import Knob, Pattern, PatternInfo, Sample, Stage, approx_tokens, synthesize

INFO = PatternInfo(
    id="vector_first",
    number=4,
    name="Sequential Hybrid (Vector-First)",
    tagline="Start fuzzy with vector search, then expand through the graph.",
    summary=(
        "The inverse of Graph-First. When a question is too broad for a rigid traversal, semantic search finds "
        "the relevant chunks first. Entities mentioned in those chunks are linked to graph nodes, and their "
        "neighbourhoods add relational context the chunks did not contain."
    ),
    columns=[
        [Stage("query", "Question", "input")],
        [Stage("vector", "Semantic search", "vector", "Top-K chunks for the question")],
        [Stage("ground", "Entity grounding", "llm", "Fast model extracts entities from the retrieved chunks")],
        [Stage("link", "Node linking", "graph", "Exact match, or Semantic Graph Search for near-miss names")],
        [Stage("expand", "Graph expansion", "graph", "1-hop and 2-hop neighbours of the seed nodes, capped")],
        [Stage("synthesis", "LLM synthesis", "llm", "Original chunks plus expanded relational context")],
        [Stage("answer", "Answer", "output")],
    ],
    how_it_works=[
        {"title": "Semantic search", "text": "Embed the question and retrieve the most relevant chunks."},
        {"title": "Entity grounding", "text": "A lightweight extractor (a fast LLM here, spaCy in production) "
                                              "identifies key entities in the retrieved chunks."},
        {"title": "Graph expansion", "text": "Those entities seed a graph query. Semantic Graph Search handles name "
                                             "mismatches ('Hinton' vs 'Geoffrey Hinton'). Their 1-hop and 2-hop "
                                             "neighbours are retrieved."},
        {"title": "Synthesis", "text": "The LLM gets the original chunks plus the expanded relational context."},
    ],
    pros=[
        {"title": "Discovers unknown unknowns", "text": "Starting fuzzy and expanding through the graph uncovers "
                                                        "connections the user did not think to ask about."},
        {"title": "Robust to poor schemas", "text": "Entities come from the retrieved text, not from the question, so "
                                                    "the question does not need to match the graph schema."},
    ],
    cons=[
        {"title": "Sequential latency", "text": "Two retrieval steps back to back, plus an extraction call."},
        {"title": "Context bloat", "text": "Expanding many seed nodes can explode into thousands of edges. Limit the "
                                           "expansion scope (see the knobs) to the most important entities."},
    ],
    when_to_use="Broad, open-ended questions where the intent is fuzzy but relational context is needed to ground "
                "the answer: forensic analysis, investigative journalism, deep research.",
    samples=[
        Sample("What were the major breakthroughs that led to modern deep learning?", "strength",
               "Fuzzy question; the graph adds the people and institutions around the breakthroughs."),
        Sample("How did public-key cryptography come about?", "strength",
               "Chunks tell the story, the graph connects inventors, awards and institutions."),
        Sample("What connects the inventors of Unix and C?", "strength", "Expansion reveals shared organizations."),
        Sample("How many laureates were born in the 1940s?", "weakness",
               "A counting question: semantic search cannot enumerate, and expansion does not help."),
    ],
    knobs=[
        Knob("top_k", "Top-K chunks", "int", 5, "Chunks from the initial semantic search", 1, 12),
        Knob("max_seeds", "Max seed entities", "int", 6, "Limit expansion to the most important entities", 1, 15),
        Knob("hops", "Expansion hops", "int", 2, "1-hop or 2-hop neighbours", 1, 2),
        Knob("max_edges", "Max expanded edges", "int", 60, "Cap against context bloat", 10, 200),
    ],
)


async def run(question: str, settings: dict[str, Any], tracer: Tracer) -> None:
    async with tracer.step("vector", "Semantic search") as step:
        chunks = await vector_search(question, k=int(settings["top_k"]))
        step.add("chunks", chunks_detail(chunks))
        step.summary = f"{len(chunks)} chunks"

    async with tracer.step("ground", "Entity grounding (fast model over the chunks)") as step:
        text = "\n\n".join(c["text"] for c in chunks)
        mentions = await extract_mentions(f"Question: {question}\n\nPassages:\n{text}", purpose="question and passages")
        mentions = mentions[: int(settings["max_seeds"])]
        step.add("json", [m.model_dump() for m in mentions], "Entities found in the chunks")
        step.summary = ", ".join(m.name for m in mentions) or "none"

    async with tracer.step("link", "Node linking") as step:
        matched, log = await resolve_entities(mentions, semantic_fallback=True)
        step.add("json", log, "Exact match, then Semantic Graph Search")
        step.summary = f"{len(matched)} seed nodes"

    async with tracer.step("expand", "Graph expansion") as step:
        ids = [n["id"] for n in matched]
        nodes, edges = await ego_graph(ids, hops=int(settings["hops"]), max_edges=int(settings["max_edges"]))
        step.add("triples", triples(nodes, edges))
        step.summary = f"{len(nodes)} nodes, {len(edges)} edges"
        await tracer.graph(nodes, edges, focus=ids)

    async with tracer.step("synthesis", "LLM synthesis") as step:
        chunk_text, graph_text = chunks_context(chunks), graph_context(nodes, edges)
        step.add("text", f"~{approx_tokens(chunk_text)} tokens of chunks + ~{approx_tokens(graph_text)} tokens of graph context",
                 "Context size")
        await synthesize(question, chunk_context=chunk_text, graph_context=graph_text)


PATTERN = Pattern(INFO, run)
