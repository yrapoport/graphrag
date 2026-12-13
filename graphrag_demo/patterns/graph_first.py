"""Pattern 3: Sequential Hybrid (Graph-First), plus its Sparse Graph corollary.

The graph is queried first. The ``source_document_ids`` of the nodes it finds
become a hard filter for the vector search, so only text from documents about
the right entities reaches the LLM.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from .. import db, llm
from ..ontology import RELATIONSHIPS
from ..retrieval import (
    chunks_context, chunks_detail, edge_map, extract_mentions, graph_context, node_map, resolve_entities,
    vector_search,
)
from ..trace import Tracer
from .base import Knob, Pattern, PatternInfo, Sample, Stage, synthesize

MAX_DOCS = 150


class Hop(BaseModel):
    relationship: str = Field(description="A relationship type from the list, e.g. AUTHORED.")
    direction: Literal["out", "in"] = Field(description="'out' follows (entry)-[r]->(x); 'in' follows (entry)<-[r]-(x).")


class TraversalPlan(BaseModel):
    reasoning: str = Field(description="One sentence: which entities hold the relevant documents.")
    hops: list[Hop] = Field(description="0 to 2 hops. Empty list = use the entry nodes' own documents.")


INFO = PatternInfo(
    id="graph_first",
    number=3,
    name="Sequential Hybrid (Graph-First)",
    tagline="Use the graph as a hard filter, then search text only inside the right documents.",
    summary=(
        "The knowledge graph is queried first to find the entities that satisfy the relational part of the "
        "question. Their source document ids become a metadata filter for the vector search, so the "
        "retrieved text belongs only to documents about those entities."
    ),
    columns=[
        [Stage("query", "Question", "input")],
        [Stage("extract", "Entity extraction", "llm", "Find entity names in the question")],
        [Stage("match", "Entry nodes", "graph", "Strict match, Semantic Graph Search as fallback")],
        [Stage("plan", "Traversal plan", "llm", "Claude picks which relationships to follow")],
        [Stage("traverse", "Graph traversal", "graph", "Cypher returns the target nodes' source_document_ids")],
        [Stage("filtered", "Filtered vector search", "vector", "WHERE chunk.document_id IN [...]"),
         Stage("fallback", "Global fallback", "vector", "No documents? Unfiltered search, with a caveat")],
        [Stage("synthesis", "LLM synthesis", "llm")],
        [Stage("answer", "Answer", "output")],
    ],
    how_it_works=[
        {"title": "Graph traversal", "text": "Find the entry node from the query (strict match or Semantic Graph "
                                             "Search), then traverse relationships to the relevant entities."},
        {"title": "Document ID extraction", "text": "The graph returns the ids of documents where those entities "
                                                    "were mentioned, e.g. ['arxiv:1706.03762', 'wiki:507174']."},
        {"title": "Filtered vector search", "text": "The vector search for the question only considers chunks of "
                                                    "those documents. This narrows the search space drastically."},
        {"title": "Synthesis", "text": "The LLM sees only chunks from the right documents, optionally enriched "
                                       "with the traversed relationships."},
        {"title": "Corollary: Sparse Graph", "text": "Dense LLM extraction is expensive. Because Graph-First relies on "
                                                     "vector search for nuance, a cheap skeletal graph (metadata or "
                                                     "spaCy) is often enough. Toggle 'Graph density' to try it."},
    ],
    pros=[
        {"title": "Grounded retrieval", "text": "Plain vector search could return text about other people just because "
                                                "it is semantically similar. Graph-First constrains it to the right entities."},
        {"title": "Token efficiency", "text": "Pre-filtering means only highly relevant chunks enter the prompt."},
    ],
    cons=[
        {"title": "Latency", "text": "The steps are sequential: the vector search waits for the graph query."},
        {"title": "Strict dependency", "text": "If the graph is missing an edge, the filtered search finds nothing even "
                                               "when the perfect document exists. Fallback: a global search with a caveat."},
    ],
    when_to_use="Entity-centric questions where you must narrow the search to a specific group of entities before "
                "reading text: legal documents of one subsidiary, manuals for one sub-assembly, papers of one author.",
    samples=[
        Sample("What do Yoshua Bengio's arXiv papers say about attention mechanisms?", "strength",
               "Graph: Bengio -AUTHORED-> papers. Text search runs only inside those papers. AUTHORED is arXiv "
               "metadata, so the sparse graph gives the same answer: the Sparse Graph corollary in action."),
        Sample("What did Turing laureates who worked at Bell Labs build there?", "strength",
               "Graph: Bell Labs <-WORKED_AT- people -DEVELOPED-> systems; text search reads only their documents. "
               "Switch to the sparse graph: DEVELOPED edges exist only from LLM extraction, the traversal finds "
               "nothing and the global fallback takes over."),
        Sample("What reinforcement learning ideas appear in Richard Sutton's papers?", "strength",
               "Filter by authorship, then semantic search inside his papers."),
        Sample("What did Ada Lovelace's papers say about neural networks?", "weakness",
               "There is no Ada Lovelace node, so only 'Neural Networks' becomes an entry node and the traversal "
               "returns other people's papers. The filter is not empty, just wrong, so the global fallback never "
               "triggers: Graph-First is only as good as the graph."),
    ],
    knobs=[
        Knob("density", "Graph density", "select", "dense",
             "Sparse = only metadata edges (Wikidata, arXiv), no LLM-extracted relationships",
             options=[{"value": "dense", "label": "Dense (LLM-extracted + metadata)"},
                      {"value": "sparse", "label": "Sparse (metadata only)"}]),
        Knob("top_k", "Top-K chunks", "int", 6, "Chunks retrieved inside the filtered documents", 1, 12),
        Knob("fallback", "Global fallback", "bool", True, "Unfiltered vector search when the graph finds no documents"),
        Knob("graph_context", "Add graph facts to prompt", "bool", True, "Also give the LLM the traversed relationships"),
    ],
)


async def _relationship_menu(ids: list[str], dense: bool) -> list[dict[str, Any]]:
    return await db.read(
        """
        MATCH (n)-[r]-(m) WHERE n.id IN $ids AND ($dense OR r.origin <> 'llm')
        RETURN n.name AS entry, type(r) AS relationship,
               CASE WHEN startNode(r) = n THEN 'out' ELSE 'in' END AS direction,
               [l IN labels(m) WHERE l <> 'Entity'][0] AS neighbour_label, count(*) AS count
        ORDER BY count DESC LIMIT 40
        """,
        {"ids": ids, "dense": dense},
    )


def _traversal_cypher(hops: list[Hop]) -> str:
    parts = ["(n)"]
    for i, hop in enumerate(hops, start=1):
        rel = f"[r{i}:{hop.relationship}]"
        parts.append(f"-{rel}->(x{i})" if hop.direction == "out" else f"<-{rel}-(x{i})")
    last = f"x{len(hops)}" if hops else "n"
    rels = [f"r{i}" for i in range(1, len(hops) + 1)]
    rel_filter = " AND ".join(f"($dense OR {r}.origin <> 'llm')" for r in rels) or "true"
    edges = ", ".join(edge_map(r) for r in rels)
    return (
        f"MATCH (n) WHERE n.id IN $ids\n"
        f"MATCH {''.join(parts)}\n"
        f"WHERE {rel_filter}\n"
        f"RETURN {node_map(last)} AS target, [{edges}] AS edges, "
        f"[x IN [{', '.join(['n'] + [f'x{i}' for i in range(1, len(hops) + 1)])}] | {node_map('x')}] AS path_nodes\n"
        f"LIMIT 200"
    )


async def run(question: str, settings: dict[str, Any], tracer: Tracer) -> None:
    dense = settings["density"] == "dense"

    async with tracer.step("extract", "Entity extraction") as step:
        mentions = await extract_mentions(question)
        step.add("json", [m.model_dump() for m in mentions], "Entities in the question")
        step.summary = ", ".join(m.name for m in mentions) or "none"

    async with tracer.step("match", "Entry nodes") as step:
        matched, log = await resolve_entities(mentions)
        step.add("json", log, "Strict match, then semantic fallback")
        ids = [n["id"] for n in matched]
        step.summary = ", ".join(n["name"] for n in matched) or "no entry node"

    targets: list[dict[str, Any]] = []
    edges: dict[str, dict] = {}
    nodes: dict[str, dict] = {n["id"]: n for n in matched}
    if ids:
        async with tracer.step("plan", "Traversal plan") as step:
            menu = await _relationship_menu(ids, dense)
            step.add("json", menu, f"Relationships around the entry nodes ({'dense' if dense else 'sparse'} graph)")
            allowed = {row["relationship"] for row in menu}
            plan = await llm.structured(
                f"Question: {question}\n\nEntry nodes: {', '.join(n['name'] for n in matched)}\n\n"
                f"Relationships available around them:\n"
                + "\n".join(f"- ({r['entry']}) {'-' if r['direction'] == 'out' else '<-'}[:{r['relationship']}]"
                            f"{'->' if r['direction'] == 'out' else '-'} (:{r['neighbour_label']})  x{r['count']}" for r in menu)
                + "\n\nRelationship meanings:\n"
                + "\n".join(f"- {name}: {desc}" for name, (_, _, desc) in RELATIONSHIPS.items())
                + "\n\nPlan a traversal from the entry nodes to the entities whose documents should be searched "
                  "to answer the question. Use relationship types from the list above (a second hop may use "
                  "any type from the meanings list). Use zero hops if the entry nodes' own documents suffice.",
                TraversalPlan,
                role="fast",
                max_tokens=1500,
            )
            hops = [h for h in plan.hops[:2] if h.relationship in RELATIONSHIPS]
            if hops and hops[0].relationship not in allowed:
                hops = []
            step.add("text", plan.reasoning, "Reasoning")
            step.summary = " -> ".join(f"{h.relationship} ({h.direction})" for h in hops) or "entry nodes' own documents"

        async with tracer.step("traverse", "Graph traversal -> document ids") as step:
            cypher = _traversal_cypher(hops)
            step.add("cypher", cypher)
            rows = await db.read(cypher, {"ids": ids, "dense": dense})
            for row in rows:
                targets.append(row["target"])
                for node in row["path_nodes"]:
                    nodes.setdefault(node["id"], node)
                for edge in row["edges"]:
                    edges.setdefault(edge["id"], edge)
            if len(ids) > 1 and rows:
                # Facts linking the traversed nodes to the other entry nodes (e.g. Person -WON-> Turing Award),
                # so the synthesis can tell which targets satisfy every part of the question.
                links = await db.read(
                    f"""
                    MATCH (a)-[r]-(b) WHERE a.id IN $path AND b.id IN $ids AND a.id <> b.id
                      AND ($dense OR r.origin <> 'llm')
                    RETURN DISTINCT {edge_map('r')} AS edge LIMIT 200
                    """,
                    {"path": list(nodes), "ids": ids, "dense": dense},
                )
                link_edges = {row["edge"]["id"]: row["edge"] for row in links}
                edges = link_edges | {k: v for k, v in edges.items() if k not in link_edges}
                step.add("text", f"{len(link_edges)} relationships link the traversed nodes to the entry nodes.",
                         "Links to entry nodes")
            doc_ids: list[str] = []
            # Zero hops: the entry nodes' own documents. Otherwise only the traversal targets: if the
            # traversal finds nothing, the filter is empty and the global fallback takes over.
            for target in targets if hops else matched:
                for doc in target.get("source_document_ids") or []:
                    if doc not in doc_ids:
                        doc_ids.append(doc)
            doc_ids = doc_ids[:MAX_DOCS]
            step.summary = f"{len({t['id'] for t in targets})} entities, {len(doc_ids)} documents"
            step.add("json", doc_ids, "Document IDs (the filter)")
        await tracer.graph(list(nodes.values()), list(edges.values()), focus=ids)
    else:
        doc_ids = []

    chunks: list[dict[str, Any]] = []
    caveat = ""
    if doc_ids:
        async with tracer.step("filtered", "Filtered vector search") as step:
            chunks = await vector_search(question, k=int(settings["top_k"]), document_ids=doc_ids)
            step.add("text", f"Searching only the {len(doc_ids)} documents returned by the graph.", "Filter")
            step.add("chunks", chunks_detail(chunks))
            step.summary = f"{len(chunks)} chunks"
    if not chunks and settings["fallback"]:
        async with tracer.step("fallback", "Global vector search (fallback)") as step:
            chunks = await vector_search(question, k=int(settings["top_k"]))
            caveat = ("## Caveat\nThe knowledge graph did not provide a document filter for this question, so the "
                      "chunks below come from an unfiltered search. Say so, and tell the user to validate the "
                      "answer against the cited sources.")
            step.add("text", "The graph produced no documents, so the search ran without a filter.", "Strict dependency")
            step.add("chunks", chunks_detail(chunks))
            step.summary = f"{len(chunks)} unfiltered chunks"

    async with tracer.step("synthesis", "LLM synthesis"):
        graph_text = ""
        if settings["graph_context"] and edges:
            graph_text = graph_context(list(nodes.values()), list(edges.values())[:80])
        await synthesize(question, chunk_context=chunks_context(chunks), graph_context=graph_text, extra=caveat)


PATTERN = Pattern(INFO, run)

