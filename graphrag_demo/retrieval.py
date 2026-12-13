"""Retrieval building blocks shared by the patterns.

* ``vector_search``: top-K semantically similar chunks (optionally pre-filtered
  by document ids, which is what Graph-First RAG needs).
* ``resolve_entities``: find graph entry nodes for names. A strict exact match
  first, then "Semantic Graph Search" over node embeddings as a fallback.
* ``ego_graph``: the 1-hop or 2-hop neighbourhood of entry nodes, with caps
  against context bloat.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from . import db, llm
from .embeddings import embed_query
from .ingest.common import normalize_name

# Cypher fragments that turn nodes and relationships into UI-friendly maps.
NODE_MAP = """{{id: {v}.id, name: {v}.name, label: [l IN labels({v}) WHERE l <> 'Entity'][0],
  description: {v}.description, origin: {v}.origin, year: {v}.year,
  source_document_ids: {v}.source_document_ids}}"""
EDGE_MAP = """{{id: elementId({r}), source: startNode({r}).id, target: endNode({r}).id, type: type({r}),
  origin: {r}.origin, year: {r}.year, source_document_ids: {r}.source_document_ids}}"""


def node_map(var: str) -> str:
    return NODE_MAP.format(v=var)


def edge_map(var: str) -> str:
    return EDGE_MAP.format(r=var)


# ------------------------------------------------------------- vector search
async def vector_search(
    query: str,
    k: int = 6,
    document_ids: list[str] | None = None,
    vector: list[float] | None = None,
) -> list[dict[str, Any]]:
    vector = vector or await embed_query(query)
    if document_ids is not None:
        # Pre-filtered search: exact cosine similarity over the allowed documents
        # only (WHERE chunk.document_id IN [...] in the article's words).
        rows = await db.read(
            """
            MATCH (c:Chunk) WHERE c.document_id IN $ids
            WITH c, vector.similarity.cosine(c.embedding, $vector) AS score
            ORDER BY score DESC LIMIT $k
            RETURN c.id AS id, c.document_id AS document_id, c.title AS title, c.url AS url,
                   c.source AS source, c.text AS text, score
            """,
            {"ids": document_ids, "vector": vector, "k": k},
        )
    else:
        rows = await db.read(
            """
            CALL db.index.vector.queryNodes($index, $k, $vector) YIELD node AS c, score
            RETURN c.id AS id, c.document_id AS document_id, c.title AS title, c.url AS url,
                   c.source AS source, c.text AS text, score
            """,
            {"index": db.CHUNK_INDEX, "k": k, "vector": vector},
        )
    for row in rows:
        row["score"] = round(row["score"], 4)
    return rows


def chunks_context(chunks: list[dict[str, Any]]) -> str:
    return "\n\n".join(f"[{i + 1}] {c['title']} ({c['url']})\n{c['text']}" for i, c in enumerate(chunks))


def chunks_detail(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: c[k] for k in ("title", "url", "source", "score", "text", "document_id")} for c in chunks]


# ---------------------------------------------------------- entity matching
class Mention(BaseModel):
    name: str = Field(description="The entity as written in the text, expanded to a full name if obvious.")
    type: Literal["Person", "Organization", "Award", "Concept", "Country", "Paper", "Unknown"]


class Mentions(BaseModel):
    entities: list[Mention]


async def extract_mentions(text: str, purpose: str = "question") -> list[Mention]:
    """Named-entity extraction with the fast model (the article: 'a lightweight
    Entity Extractor (like a fast LLM or SpaCy)')."""
    result = await llm.structured(
        f"Extract the named entities (people, organizations, awards, concepts/technologies, countries, "
        f"papers) mentioned in this {purpose}. Return at most 8, most important first.\n\n{text}",
        Mentions,
        role="fast",
        max_tokens=1500,
    )
    return result.entities[:8]


async def strict_match(names: list[str]) -> list[dict[str, Any]]:
    keys = [normalize_name(n) for n in names if normalize_name(n)]
    if not keys:
        return []
    return await db.read(
        f"""
        UNWIND $keys AS key
        MATCH (n:Entity) WHERE n.name_lc = key OR key IN n.aliases
        WITH key, n ORDER BY CASE n.origin WHEN 'wikidata' THEN 0 WHEN 'arxiv' THEN 1 ELSE 2 END
        WITH key, collect(n)[0] AS n
        RETURN key, {node_map('n')} AS node
        """,
        {"keys": keys},
    )


async def semantic_node_search(text: str, k: int = 3, label: str | None = None) -> list[dict[str, Any]]:
    """Semantic Graph Search: nearest entity nodes by embedding similarity.

    Embeddings of very short strings (a bare surname) are noisy, so candidates
    from the vector index are merged with nodes whose name contains every word
    of the mention, and re-ranked by: cosine similarity + 0.1 for a token match
    + a small bonus for well-connected nodes. Scores are therefore heuristic,
    which is the article's warning: similarity always returns *something*.
    """
    vector = await embed_query(text)
    tokens = [t for t in normalize_name(text).split() if len(t) >= 3][:4]
    rows = await db.read(
        f"""
        CALL () {{
          CALL db.index.vector.queryNodes($index, 25, $vector) YIELD node RETURN node
          UNION
          MATCH (node:Entity) WHERE size($tokens) > 0 AND all(t IN $tokens WHERE node.name_lc CONTAINS t)
          RETURN node LIMIT 25
        }}
        WITH DISTINCT node AS n WHERE $label IS NULL OR $label IN labels(n)
        WITH n, vector.similarity.cosine(n.embedding, $vector) AS similarity,
             CASE WHEN size($tokens) > 0 AND all(t IN $tokens WHERE n.name_lc CONTAINS t) THEN 0.1 ELSE 0.0 END AS token_bonus,
             0.04 * log10(COUNT {{ (n)--() }} + 1) AS importance
        RETURN {node_map('n')} AS node, similarity + token_bonus + importance AS score, similarity
        ORDER BY score DESC LIMIT $k
        """,
        {"index": db.ENTITY_INDEX, "k": k, "vector": vector, "label": label, "tokens": tokens},
    )
    for row in rows:
        row["score"] = round(row["score"], 4)
        row["similarity"] = round(row["similarity"], 4)
    return rows


async def resolve_entities(
    mentions: list[Mention],
    semantic_fallback: bool = True,
    min_score: float = 0.9,  # calibrated: true matches score >= 0.92, look-alike names 0.80 to 0.86
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Map mentions to graph nodes. Returns (matched nodes, a per-mention log)."""
    exact = {row["key"]: row["node"] for row in await strict_match([m.name for m in mentions])}
    matched: dict[str, dict[str, Any]] = {}
    log: list[dict[str, Any]] = []
    for mention in mentions:
        node = exact.get(normalize_name(mention.name))
        if node:
            matched[node["id"]] = node
            log.append({"mention": mention.name, "method": "exact", "node": node["name"], "label": node["label"]})
            continue
        if not semantic_fallback:
            log.append({"mention": mention.name, "method": "none", "node": None})
            continue
        label = mention.type if mention.type not in ("Unknown", "Paper") else None
        hits = await semantic_node_search(mention.name, k=1, label=label)
        if hits and hits[0]["score"] >= min_score:
            node = hits[0]["node"]
            matched[node["id"]] = node
            log.append({"mention": mention.name, "method": "semantic", "node": node["name"],
                        "label": node["label"], "score": hits[0]["score"]})
        else:
            best = hits[0] if hits else None
            log.append({"mention": mention.name, "method": "no match", "node": None,
                        "closest": best["node"]["name"] if best else None, "score": best["score"] if best else None})
    return list(matched.values()), log


# ---------------------------------------------------------------- ego graph
async def ego_graph(
    node_ids: list[str],
    hops: int = 1,
    per_node: int = 12,
    max_edges: int = 80,
    include_llm_edges: bool = True,
    rel_types: list[str] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Neighbourhood of the entry nodes. Hub nodes are not expanded at hop 2
    (otherwise 'Turing Award' alone would pull in every laureate)."""
    nodes: dict[str, dict[str, Any]] = {}
    edges: dict[str, dict[str, Any]] = {}
    frontier = list(node_ids)
    for hop in range(hops):
        if not frontier or len(edges) >= max_edges:
            break
        limit = per_node if hop == 0 else max(3, per_node // 3)
        rows = await db.read(
            f"""
            UNWIND $ids AS id
            MATCH (n {{id: id}}) WHERE n:Entity OR n:Paper
            WITH n WHERE $hop = 0 OR COUNT {{ (n)--() }} <= 60
            CALL (n) {{
              MATCH (n)-[r]-(m) WHERE (m:Entity OR m:Paper)
                AND ($include_llm OR r.origin <> 'llm')
                AND ($types IS NULL OR type(r) IN $types)
              WITH r, m ORDER BY CASE r.origin WHEN 'wikidata' THEN 0 WHEN 'arxiv' THEN 1 ELSE 2 END,
                                 COUNT {{ (m)--() }} DESC
              LIMIT $limit
              RETURN r, m
            }}
            RETURN {node_map('n')} AS n, {edge_map('r')} AS r, {node_map('m')} AS m
            """,
            {"ids": frontier, "limit": limit, "include_llm": include_llm_edges, "types": rel_types, "hop": hop},
        )
        next_frontier = []
        for row in rows:
            nodes.setdefault(row["n"]["id"], row["n"])
            if row["m"]["id"] not in nodes:
                nodes[row["m"]["id"]] = row["m"]
                next_frontier.append(row["m"]["id"])
            edges.setdefault(row["r"]["id"], row["r"])
            if len(edges) >= max_edges:
                break
        frontier = next_frontier
    for node_id in node_ids:  # keep isolated entry nodes visible
        if node_id not in nodes:
            rows = await db.read(f"MATCH (n {{id: $id}}) RETURN {node_map('n')} AS n", {"id": node_id})
            if rows:
                nodes[node_id] = rows[0]["n"]
    return list(nodes.values()), list(edges.values())


def triples(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> list[str]:
    names = {n["id"]: n["name"] for n in nodes}
    out = []
    for e in edges:
        year = f" (year: {e['year']})" if e.get("year") else ""
        out.append(f"{names.get(e['source'], e['source'])} -[{e['type']}{year}]-> {names.get(e['target'], e['target'])}")
    return out


def graph_context(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> str:
    lines = triples(nodes, edges)
    described = [f"- {n['name']} ({n['label']}): {n['description']}" for n in nodes if n.get("description")][:25]
    text = "Relationships:\n" + "\n".join(lines)
    if described:
        text += "\n\nEntities:\n" + "\n".join(described)
    return text


async def nodes_by_ids(ids: list[str]) -> list[dict[str, Any]]:
    rows = await db.read(f"MATCH (n) WHERE n.id IN $ids RETURN {node_map('n')} AS n", {"ids": ids})
    return [r["n"] for r in rows]
