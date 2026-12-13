"""Pattern 6: Agentic GraphRAG.

An autonomous agent (Claude with tool use) navigates between the graph and the
vector store in a Reason-Act-Observe loop, keeping a scratchpad of facts,
until it can answer. Implemented as a manual agent loop so every reasoning
step and tool call can be shown live in the UI.
"""

from __future__ import annotations

import json
from typing import Any

from .. import db, llm
from ..retrieval import edge_map, node_map, semantic_node_search, strict_match, vector_search
from ..trace import Tracer
from .base import Knob, Pattern, PatternInfo, Sample, Stage

TOOLS: list[dict[str, Any]] = [
    {
        "name": "find_nodes",
        "description": "Find graph nodes by name. Tries an exact name match, then semantic similarity over node "
                       "embeddings. Returns node ids, labels and descriptions. Use this to get entry points.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Entity name, e.g. 'Geoffrey Hinton' or 'Bell Labs'."},
            },
            "required": ["name"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_neighbors",
        "description": "List relationships of one node (by id), optionally only one relationship type. Returns "
                       "triples with neighbour ids, so you can keep traversing.",
        "input_schema": {
            "type": "object",
            "properties": {
                "node_id": {"type": "string"},
                "relationship": {"type": "string", "description": "Optional relationship type filter, e.g. STUDENT_OF."},
                "limit": {"type": "integer", "description": "Max relationships to return (default 25)."},
            },
            "required": ["node_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "query_graph",
        "description": "Run a read-only Cypher query against the knowledge graph (for counts, filters, paths). "
                       "Returns at most 50 rows.",
        "input_schema": {
            "type": "object",
            "properties": {"cypher_statement": {"type": "string"}},
            "required": ["cypher_statement"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_documents",
        "description": "Semantic search over document chunks (Wikipedia articles, arXiv abstracts). Optionally "
                       "restrict to document ids taken from a node's source_document_ids.",
        "input_schema": {
            "type": "object",
            "properties": {
                "semantic_query": {"type": "string"},
                "document_id_filter": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["semantic_query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "note_fact",
        "description": "Save a fact you have verified to your scratchpad memory, with its source.",
        "input_schema": {
            "type": "object",
            "properties": {"fact": {"type": "string"}, "source": {"type": "string"}},
            "required": ["fact"],
            "additionalProperties": False,
        },
    },
]

SYSTEM_TEMPLATE = """You are a research agent answering questions with a knowledge graph (Neo4j) and a document \
store about Turing Award laureates and the history of computing.

Graph schema:
{schema}
Every node has an `id` property; nodes and relationships have `source_document_ids` linking them to documents.

Work in a Reason -> Act -> Observe loop:
- Start by finding entry nodes, then traverse relationships step by step.
- When structure is not enough, read the text: search documents, ideally filtered by a node's source_document_ids.
- Record each verified fact with note_fact. If a path is a dead end, backtrack and try another.
- Be efficient: you have a limited budget of tool calls.

When you have enough, write the final answer in Markdown: concise, citing sources (document titles or "graph"). \
If the information is not available, say what you found and what is missing."""

INFO = PatternInfo(
    id="agentic",
    number=6,
    name="Agentic GraphRAG",
    tagline="An autonomous agent explores the graph and the documents until it can answer.",
    summary=(
        "Instead of a single, predetermined retrieval pass, an agent with tools for both stores decides at each "
        "step what to do next: traverse an edge, run a query, or read the text behind a node."
    ),
    columns=[
        [Stage("query", "Question", "input")],
        [Stage("reason", "Reason", "llm", "Claude decides what it needs next (summarized thinking shown)")],
        [Stage("act_graph", "Act: graph tools", "graph", "find_nodes, get_neighbors, query_graph(cypher)"),
         Stage("act_vector", "Act: document search", "vector", "search_documents(query, document_id_filter)")],
        [Stage("memory", "Observe + scratchpad", "logic", "Tool results come back; verified facts are noted")],
        [Stage("answer", "Answer", "output")],
    ],
    how_it_works=[
        {"title": "Tool provisioning", "text": "The agent gets tools such as query_graph(cypher_statement) and "
                                               "search_documents(semantic_query, document_id_filter)."},
        {"title": "The ReAct loop", "text": "Reason about what to find, act by querying the graph or the vector store, "
                                            "observe the result, repeat."},
        {"title": "Memory", "text": "A scratchpad of facts discovered along the traversal path."},
    ],
    pros=[
        {"title": "Unbounded reasoning", "text": "Can answer questions that need unpredictable traversal paths, which "
                                                 "static pipelines cannot."},
        {"title": "Self-correction", "text": "If it queries the wrong node, it notices and tries another path."},
    ],
    cons=[
        {"title": "Large latency", "text": "5, 10 or 20 sequential LLM calls per question: minutes, not seconds."},
        {"title": "Cost", "text": "Unbounded loops mean unbounded tokens. Cap the steps (see the knob) or route each "
                                  "step to a model that fits its complexity."},
    ],
    when_to_use="Offline, complex, open-ended analytical questions that need deep multi-step reasoning. Generally not "
                "suitable for real-time chatbots.",
    samples=[
        Sample("Trace Edmund M. Clarke's academic lineage back through his doctoral advisors, and summarize what each "
               "person is known for.", "strength",
               "Multi-hop traversal (Clarke, Constable, Kleene, Church, Veblen, ...) plus reading text at each hop."),
        Sample("Which Turing laureates share an institution with Geoffrey Hinton, and what did each of them work on there?",
               "strength", "Unpredictable path: institution -> people -> documents."),
        Sample("Investigate how cryptography research spread across institutions among Turing laureates.", "strength",
               "Open-ended research question."),
        Sample("What is the RSA algorithm?", "weakness",
               "One vector search would do. The agent makes several Opus calls and uses about 4x the tokens and twice "
               "the time of Vector-Only for the same answer."),
    ],
    knobs=[
        Knob("max_steps", "Max agent turns", "int", 8,
             "Budget of Reason-Act-Observe turns. On the last turn tools are disabled and the agent must answer "
             "with what it has", 2, 15),
    ],
)


class AgentTools:
    def __init__(self, tracer: Tracer) -> None:
        self.tracer = tracer
        self.nodes: dict[str, dict] = {}
        self.edges: dict[str, dict] = {}
        self.scratchpad: list[dict[str, str]] = []

    async def _show(self, nodes: list[dict], edges: list[dict], focus: list[str]) -> None:
        for n in nodes:
            self.nodes.setdefault(n["id"], n)
        for e in edges:
            self.edges.setdefault(e["id"], e)
        await self.tracer.graph(nodes, edges, focus=focus)

    async def find_nodes(self, name: str) -> Any:
        exact = await strict_match([name])
        nodes = [row["node"] for row in exact]
        method = "exact"
        if not nodes:
            hits = await semantic_node_search(name, k=5)
            nodes = [h["node"] | {"similarity": h["score"]} for h in hits]
            method = "semantic"
        await self._show(nodes, [], [n["id"] for n in nodes])
        return {"method": method, "nodes": [_compact(n) for n in nodes]}

    async def get_neighbors(self, node_id: str, relationship: str | None = None, limit: int = 25) -> Any:
        rows = await db.read(
            f"""
            MATCH (n {{id: $id}})-[r]-(m)
            WHERE (n:Entity OR n:Paper) AND ($rel IS NULL OR type(r) = $rel)
            RETURN {node_map('n')} AS n, {edge_map('r')} AS r, {node_map('m')} AS m
            LIMIT $limit
            """,
            {"id": node_id, "rel": relationship, "limit": min(int(limit or 25), 60)},
        )
        if not rows:
            return {"error": f"No relationships found for node id {node_id!r}" + (f" with type {relationship}" if relationship else "")}
        nodes = [rows[0]["n"]] + [row["m"] for row in rows]
        edges = [row["r"] for row in rows]
        await self._show(nodes, edges, [node_id])
        names = {n["id"]: n["name"] for n in nodes}
        return {
            "node": _compact(rows[0]["n"]),
            "relationships": [
                {"triple": f"{names[e['source']]} -[{e['type']}]-> {names[e['target']]}",
                 "neighbour_id": e["target"] if e["source"] == node_id else e["source"],
                 **({"year": e["year"]} if e.get("year") else {})}
                for e in edges
            ],
        }

    async def query_graph(self, cypher_statement: str) -> Any:
        rows = await db.run_llm_cypher(cypher_statement, limit=50)
        return {"rows": rows}

    async def search_documents(self, semantic_query: str, document_id_filter: list[str] | None = None) -> Any:
        chunks = await vector_search(semantic_query, k=5, document_ids=document_id_filter or None)
        return {"chunks": [{"title": c["title"], "document_id": c["document_id"], "score": c["score"],
                            "text": c["text"][:900]} for c in chunks]}

    async def note_fact(self, fact: str, source: str = "") -> Any:
        self.scratchpad.append({"fact": fact, "source": source})
        return {"saved": True, "facts_in_scratchpad": len(self.scratchpad)}


def _compact(node: dict) -> dict:
    keep = ("id", "name", "label", "description", "year", "similarity")
    out = {k: node[k] for k in keep if node.get(k) is not None}
    docs = node.get("source_document_ids") or []
    if docs:
        out["source_document_ids"] = docs[:15]
    return out


STAGE_FOR_TOOL = {"find_nodes": "act_graph", "get_neighbors": "act_graph", "query_graph": "act_graph",
                  "search_documents": "act_vector", "note_fact": "memory"}


async def run(question: str, settings: dict[str, Any], tracer: Tracer) -> None:
    schema = await db.graph_schema()
    system = SYSTEM_TEMPLATE.format(schema=schema)
    tools = AgentTools(tracer)
    messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
    max_turns = int(settings["max_steps"])

    for turn in range(1, max_turns + 1):
        last_turn = turn == max_turns
        if last_turn:
            messages.append({"role": "user", "content": "Your tool budget is used up. Write the final answer now "
                                                        "from what you have found."})
        async with tracer.step("reason", f"Reason (turn {turn})") as step:
            thinking, text = [], []
            message = None
            async for kind, payload in llm.agent_turn(system=system, messages=messages, tools=TOOLS,
                                                      tool_choice={"type": "none"} if last_turn else None):
                if kind == "thinking":
                    thinking.append(payload)
                elif kind == "text":
                    text.append(payload)
                    await tracer.answer_delta(payload)
                else:
                    message = payload
            tool_uses = [b for b in message.content if b.type == "tool_use"]
            if "".join(thinking).strip():
                step.add("text", "".join(thinking).strip(), "Reasoning (summarized)")
            if tool_uses:
                if text:  # narration before a tool call is not the answer
                    step.add("text", "".join(text).strip(), "Agent note")
                    await tracer.answer_reset()
                step.summary = ", ".join(b.name for b in tool_uses)
            else:
                step.summary = "final answer"

        messages.append({"role": "assistant", "content": message.content})
        if not tool_uses:
            break
        if message.stop_reason == "max_tokens":
            break

        results = []
        for block in tool_uses:
            stage = STAGE_FOR_TOOL.get(block.name, "act_graph")
            async with tracer.step(stage, f"Act: {block.name}") as step:
                step.add("json", block.input, "Input")
                if block.name == "query_graph":
                    step.add("cypher", block.input.get("cypher_statement", ""))
                try:
                    handler = getattr(tools, block.name)
                    output = await handler(**block.input)
                    is_error = isinstance(output, dict) and "error" in output
                except Exception as exc:  # report tool errors back to the agent
                    output, is_error = {"error": str(exc)[:500]}, True
                content = json.dumps(output, default=str, ensure_ascii=False)[:12000]
                step.add("json", output, "Observation")
                step.summary = "error" if is_error else _observation_summary(block.name, output)
                if block.name == "note_fact":
                    step.add("scratchpad", tools.scratchpad)
            results.append({"type": "tool_result", "tool_use_id": block.id, "content": content, "is_error": is_error})
        messages.append({"role": "user", "content": results})


def _observation_summary(name: str, output: Any) -> str:
    if name == "find_nodes":
        return f"{len(output['nodes'])} nodes ({output['method']})"
    if name == "get_neighbors":
        return f"{len(output['relationships'])} relationships"
    if name == "query_graph":
        return f"{len(output['rows'])} rows"
    if name == "search_documents":
        return f"{len(output['chunks'])} chunks"
    return "noted"


PATTERN = Pattern(INFO, run)
