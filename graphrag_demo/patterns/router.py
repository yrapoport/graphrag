"""Pattern 5: The Adaptive Router Agent.

A fast model classifies each question by intent, entity density and relational
complexity, and sends it down exactly one pipeline.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .. import llm
from ..trace import Tracer
from . import graph_first, parallel_hybrid, text2cypher, vector_first, vector_only
from .base import Knob, Pattern, PatternInfo, Sample, Stage

ROUTES: dict[str, Pattern] = {
    "cypher": text2cypher.PATTERN,
    "vector": vector_only.PATTERN,
    "graph_first": graph_first.PATTERN,
    "vector_first": vector_first.PATTERN,
    "parallel_hybrid": parallel_hybrid.PATTERN,
}

ROUTER_PROMPT = """You are a query router. Analyze the user's query and choose the retrieval pipeline.

- "cypher": counts, averages, rankings, lists filtered by exact attributes, shortest paths or exact relationships \
between named entities ("How many...", "Which ... the most", "Who won in 1995").
- "vector": simple explanations, definitions or summaries of a single topic ("What is ...", "Explain ...").
- "graph_first": questions about documents or text related to specific entities or to entities reached through a \
relationship ("What do X's papers say about Y", "What did people who worked at Z build").
- "vector_first": fuzzy, open-ended questions that need discovery of related entities ("What led to ...", \
"What are the risks/connections around ...").
- "parallel_hybrid": highly complex, multi-faceted questions that need both exact facts and narrative context.

The knowledge base covers Turing Award laureates, their institutions, awards, advisors and students, Wikipedia \
articles about them and key computing concepts, and arXiv papers by some of them."""


class RouteDecision(BaseModel):
    route: Literal["cypher", "vector", "graph_first", "vector_first", "parallel_hybrid"]
    reasoning: str = Field(description="One sentence explaining the choice.")
    confidence: float = Field(description="0.0 to 1.0")


INFO = PatternInfo(
    id="router",
    number=5,
    name="The Adaptive Router Agent",
    tagline="A fast classifier picks the right pipeline for each question.",
    summary=(
        "Each of the patterns above has strengths, so hardcoding one retrieval path for every query is not "
        "optimal. A router (a fast LLM or a fine-tuned classifier) analyzes the question and executes only the "
        "pipeline that suits it."
    ),
    columns=[
        [Stage("query", "Question", "input")],
        [Stage("route", "Router (fast LLM)", "llm", "Intent, entity density, relational complexity -> JSON decision")],
        [Stage("route_cypher", "Text-to-Cypher", "graph"),
         Stage("route_vector", "Vector-Only", "vector"),
         Stage("route_graph_first", "Graph-First", "graph"),
         Stage("route_vector_first", "Vector-First", "vector"),
         Stage("route_parallel_hybrid", "Parallel Hybrid", "logic")],
        [Stage("answer", "Answer", "output")],
    ],
    how_it_works=[
        {"title": "The routing prompt", "text": "A small, fast model (Claude Haiku here) gets a system prompt that "
                                                "describes each pipeline and its use cases, and returns a JSON decision."},
        {"title": "Execution", "text": "The orchestration layer (plain Python here) reads the JSON and runs only the "
                                       "selected pipeline."},
    ],
    pros=[
        {"title": "Cost and latency optimization", "text": "Simple questions go to cheap, fast pipelines (Vector-Only, "
                                                           "Text-to-Cypher) instead of paying for dual retrieval every time."},
    ],
    cons=[
        {"title": "Router overhead", "text": "An extra LLM call at the start of every query adds a little latency and cost."},
        {"title": "Misclassification", "text": "A wrong decision sends the question down a pipeline that will almost "
                                               "certainly fail. Use 'Force route' to see the damage."},
    ],
    when_to_use="User-facing enterprise chatbots and generic search bars, where questions vary greatly in structure "
                "and intent. If you cannot predict what users will ask, use a router.",
    samples=[
        Sample("How many Turing Award laureates are citizens of the United Kingdom?", "strength", "Expect: cypher."),
        Sample("What is a Bayesian network?", "strength", "Expect: vector."),
        Sample("What do Geoffrey Hinton's arXiv papers say about capsules?", "strength", "Expect: graph_first."),
        Sample("What ideas connect early AI research to today's deep learning?", "strength", "Expect: vector_first."),
        Sample("Compare the careers of Diffie and Hellman and explain their invention.", "strength",
               "Expect: parallel_hybrid."),
        Sample("Cryptography laureates", "weakness",
               "Terse and ambiguous: the router picks Graph-First with low confidence, and the answer, built from a "
               "few text chunks, names only some of them. Force the Text-to-Cypher route to get the full list."),
    ],
    knobs=[
        Knob("force_route", "Force route", "select", "auto",
             "Override the router to see what happens with a wrong decision",
             options=[{"value": "auto", "label": "Auto (let the router decide)"},
                      {"value": "cypher", "label": "Text-to-Cypher"}, {"value": "vector", "label": "Vector-Only"},
                      {"value": "graph_first", "label": "Graph-First"}, {"value": "vector_first", "label": "Vector-First"},
                      {"value": "parallel_hybrid", "label": "Parallel Hybrid"}]),
    ],
)


async def run(question: str, settings: dict[str, Any], tracer: Tracer) -> None:
    async with tracer.step("route", "Router decision") as step:
        decision = await llm.structured(question, RouteDecision, system=ROUTER_PROMPT, role="fast",
                                        max_tokens=1000, cache_system=True)
        step.add("route", decision.model_dump(), "Router output (JSON)")
        route = decision.route
        if settings["force_route"] != "auto":
            route = settings["force_route"]
            step.add("text", f"Overridden by the user: forced to '{route}' (router chose '{decision.route}').", "Override")
        step.summary = f"-> {decision.route} ({decision.confidence:.0%})"
        if route != decision.route:
            step.summary = f"forced -> {route} (router chose {decision.route})"

    chosen = ROUTES[route]
    tracer.stage_alias = f"route_{route}"
    tracer.title_prefix = f"[{chosen.info.name.split(' (')[0]}] "
    try:
        await chosen.run(question, chosen.info.defaults(), tracer)
    finally:
        tracer.stage_alias, tracer.title_prefix = None, ""


PATTERN = Pattern(INFO, run)
