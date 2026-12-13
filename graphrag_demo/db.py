"""Neo4j access.

One Neo4j instance plays both roles the article describes:

* **Graph database**: ``:Entity`` nodes (Person, Organization, Award, Concept,
  Country), ``:Paper`` nodes and typed relationships between them.
* **Vector database**: ``:Chunk`` nodes holding document text and an embedding,
  served by Neo4j's native vector index.

Chunks are deliberately *not* connected to entities by relationships. The two
stores are linked only through document ids (``Chunk.document_id`` and the
``source_document_ids`` list on graph elements), exactly like a separate vector
DB plus graph DB would be.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

from neo4j import AsyncDriver, AsyncGraphDatabase, unit_of_work
from neo4j.exceptions import Neo4jError

from .config import get_settings
from .embeddings import DIMENSIONS

ENTITY_INDEX = "entity_embedding"
CHUNK_INDEX = "chunk_embedding"

SCHEMA_STATEMENTS = [
    "CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (n:Entity) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT paper_id IF NOT EXISTS FOR (n:Paper) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id IF NOT EXISTS FOR (n:Chunk) REQUIRE n.id IS UNIQUE",
    "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (n:Document) REQUIRE n.id IS UNIQUE",
    "CREATE INDEX entity_name_lc IF NOT EXISTS FOR (n:Entity) ON (n.name_lc)",
    "CREATE INDEX chunk_document IF NOT EXISTS FOR (n:Chunk) ON (n.document_id)",
    f"""CREATE VECTOR INDEX {ENTITY_INDEX} IF NOT EXISTS FOR (n:Entity) ON n.embedding
        OPTIONS {{indexConfig: {{`vector.dimensions`: {DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}""",
    f"""CREATE VECTOR INDEX {CHUNK_INDEX} IF NOT EXISTS FOR (n:Chunk) ON n.embedding
        OPTIONS {{indexConfig: {{`vector.dimensions`: {DIMENSIONS}, `vector.similarity_function`: 'cosine'}}}}""",
]

# Labels and properties hidden from the LLM in the Text-to-Cypher schema.
INTERNAL_LABELS = {"Entity", "Chunk", "Document"}
INTERNAL_PROPERTIES = {"embedding", "name_lc", "aliases", "source_document_ids", "origin", "id"}

WRITE_CLAUSES = re.compile(
    r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD\s+CSV|FOREACH|CALL\s+dbms|CALL\s+db\.create|apoc\.)",
    re.IGNORECASE,
)


@lru_cache(maxsize=1)
def driver() -> AsyncDriver:
    s = get_settings().neo4j
    return AsyncGraphDatabase.driver(s.uri, auth=(s.user, s.password))


async def close() -> None:
    if driver.cache_info().currsize:
        await driver().close()
        driver.cache_clear()


async def read(query: str, params: dict[str, Any] | None = None, timeout: float = 20.0) -> list[dict[str, Any]]:
    """Run a query in a READ transaction (the server refuses writes in it)."""

    @unit_of_work(timeout=timeout)
    async def work(tx):
        result = await tx.run(query, params or {})
        return [record.data() async for record in result]

    async with driver().session() as session:
        return await session.execute_read(work)


async def write(query: str, params: dict[str, Any] | None = None) -> None:
    async def work(tx):
        result = await tx.run(query, params or {})
        await result.consume()

    async with driver().session() as session:
        await session.execute_write(work)


async def ensure_schema() -> None:
    for statement in SCHEMA_STATEMENTS:
        await write(statement)


async def ping() -> bool:
    try:
        await driver().verify_connectivity()
        return True
    except Exception:
        return False


def is_read_only(cypher: str) -> bool:
    """Defence in depth for LLM-written Cypher (it also runs in a read transaction)."""
    without_strings = re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", "''", cypher)
    return WRITE_CLAUSES.search(without_strings) is None


async def run_llm_cypher(cypher: str, limit: int = 200) -> list[dict[str, Any]]:
    if not is_read_only(cypher):
        raise ValueError("Only read-only Cypher is allowed (no CREATE/MERGE/SET/DELETE/...).")
    rows = await read(cypher, timeout=15.0)
    return rows[:limit]


# ---------------------------------------------------------------- schema text
_schema_cache: str | None = None


async def graph_schema(refresh: bool = False) -> str:
    """The graph schema as text for the LLM (the article's "Schema Injection")."""
    global _schema_cache
    if _schema_cache and not refresh:
        return _schema_cache

    props = await read(
        "CALL db.schema.nodeTypeProperties() YIELD nodeLabels, propertyName, propertyTypes "
        "RETURN nodeLabels, propertyName, propertyTypes"
    )
    by_label: dict[str, dict[str, str]] = {}
    for row in props:
        labels = [label for label in row["nodeLabels"] if label not in INTERNAL_LABELS]
        if not labels or not row["propertyName"] or row["propertyName"] in INTERNAL_PROPERTIES:
            continue
        if set(row["nodeLabels"]) & {"Chunk", "Document"}:
            continue
        for label in labels:
            types = "|".join(t.replace("String", "STRING").replace("Long", "INTEGER") for t in row["propertyTypes"] or [])
            by_label.setdefault(label, {})[row["propertyName"]] = types

    rel_patterns = await read(
        """
        MATCH (a)-[r]->(b)
        WITH [l IN labels(a) WHERE NOT l IN $internal][0] AS src, type(r) AS rel,
             [l IN labels(b) WHERE NOT l IN $internal][0] AS dst
        RETURN src, rel, dst, count(*) AS n ORDER BY n DESC
        """,
        {"internal": list(INTERNAL_LABELS)},
    )
    rel_props = await read(
        "CALL db.schema.relTypeProperties() YIELD relType, propertyName, propertyTypes "
        "RETURN relType, propertyName, propertyTypes"
    )
    rel_prop_text: dict[str, list[str]] = {}
    for row in rel_props:
        name = row["propertyName"]
        if name and name not in INTERNAL_PROPERTIES:
            rel = row["relType"].strip(":`")
            rel_prop_text.setdefault(rel, []).append(f"{name}: {'|'.join(row['propertyTypes'] or [])}")

    lines = ["Node labels and properties:"]
    for label in sorted(by_label):
        fields = ", ".join(f"{k}: {v}" for k, v in sorted(by_label[label].items()))
        lines.append(f"- (:{label} {{{fields}}})")
    lines.append("\nRelationships (with counts):")
    for row in rel_patterns:
        if row["src"] and row["dst"]:
            extra = rel_prop_text.get(row["rel"])
            suffix = f" {{{', '.join(extra)}}}" if extra else ""
            lines.append(f"- (:{row['src']})-[:{row['rel']}{suffix}]->(:{row['dst']})  [{row['n']}]")
    _schema_cache = "\n".join(lines)
    return _schema_cache


async def stats() -> dict[str, Any]:
    labels = await read(
        """
        MATCH (n) WITH [l IN labels(n) WHERE l <> 'Entity'][0] AS label
        RETURN label, count(*) AS n ORDER BY n DESC
        """
    )
    rels = await read("MATCH ()-[r]->() RETURN r.origin AS origin, count(*) AS n ORDER BY n DESC")
    return {
        "nodes": {row["label"]: row["n"] for row in labels if row["label"]},
        "relationships_by_origin": {row["origin"] or "unknown": row["n"] for row in rels},
    }


__all__ = [
    "Neo4jError",
    "driver",
    "read",
    "write",
    "ensure_schema",
    "graph_schema",
    "run_llm_cypher",
    "is_read_only",
    "stats",
    "ping",
    "close",
]
