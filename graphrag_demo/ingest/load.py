"""Load a graph snapshot into Neo4j and compute embeddings."""

from __future__ import annotations

import asyncio
import time
from collections import defaultdict

from .. import db
from ..embeddings import embed_texts
from ..ontology import ENTITY_LABELS, RELATIONSHIPS
from .common import Entity, GraphBuilder, normalize_name

BATCH = 500


def _batches(rows: list, size: int = BATCH):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def _entity_text(e: Entity) -> str:
    text = f"{e.name} ({e.label})"
    return f"{text}: {e.description}" if e.description else text


async def load(graph: GraphBuilder, wipe: bool = True) -> None:
    started = time.time()
    if wipe:
        print("  load: clearing database")
        while True:  # delete in batches to keep transactions small
            rows = await db.read("MATCH (n) RETURN count(n) AS n")
            if rows[0]["n"] == 0:
                break
            await db.write("MATCH (n) WITH n LIMIT 5000 DETACH DELETE n")
    await db.ensure_schema()

    # ----------------------------------------------------------- embeddings
    entities = list(graph.entities.values())
    graph_entities = [e for e in entities if e.label != "Paper"]
    print(f"  load: embedding {len(graph_entities)} entities and {len(graph.chunks)} chunks (local model)")
    entity_vectors = await asyncio.to_thread(embed_texts, [_entity_text(e) for e in graph_entities])
    vector_by_id = {e.id: v for e, v in zip(graph_entities, entity_vectors)}
    chunks = sorted(graph.chunks.values(), key=lambda c: (c.document_id, c.seq))
    chunk_vectors = await asyncio.to_thread(embed_texts, [f"{c.title}\n{c.text}" for c in chunks])

    # --------------------------------------------------------------- nodes
    by_label: dict[str, list[dict]] = defaultdict(list)
    for e in entities:
        if e.label not in ENTITY_LABELS:
            continue
        by_label[e.label].append({
            "id": e.id,
            "props": {
                **{k: v for k, v in e.props.items() if v is not None},
                "name": e.name,
                "name_lc": normalize_name(e.name),
                "aliases": [normalize_name(a) for a in e.aliases],
                "description": e.description,
                "origin": e.origin,
                "source_document_ids": e.source_document_ids,
            },
            "embedding": vector_by_id.get(e.id),
        })
    for label, rows in by_label.items():
        base = "Paper" if label == "Paper" else "Entity"
        for batch in _batches(rows):
            await db.write(
                f"""
                UNWIND $rows AS row
                MERGE (n:{base} {{id: row.id}})
                SET n:{label}, n += row.props
                WITH n, row WHERE row.embedding IS NOT NULL
                CALL db.create.setNodeVectorProperty(n, 'embedding', row.embedding)
                """,
                {"rows": batch},
            )
        print(f"  load: {len(rows)} :{label}")

    # ------------------------------------------------------- relationships
    by_type: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for r in graph.relations.values():
        if r.type not in RELATIONSHIPS:
            continue
        src = "Paper" if graph.entities[r.source].label == "Paper" else "Entity"
        dst = "Paper" if graph.entities[r.target].label == "Paper" else "Entity"
        by_type[(r.type, src, dst)].append({
            "source": r.source, "target": r.target,
            "props": {**{k: v for k, v in r.props.items() if v is not None},
                      "origin": r.origin, "source_document_ids": r.source_document_ids},
        })
    for (rel_type, src, dst), rows in by_type.items():
        for batch in _batches(rows):
            await db.write(
                f"""
                UNWIND $rows AS row
                MATCH (a:{src} {{id: row.source}}), (b:{dst} {{id: row.target}})
                MERGE (a)-[r:{rel_type}]->(b)
                SET r += row.props
                """,
                {"rows": batch},
            )
    print(f"  load: {len(graph.relations)} relationships")

    # ------------------------------------------------- documents and chunks
    for batch in _batches([d.__dict__ for d in graph.documents.values()]):
        await db.write("UNWIND $rows AS row MERGE (d:Document {id: row.id}) SET d += row", {"rows": batch})
    chunk_rows = [{**c.__dict__, "embedding": v} for c, v in zip(chunks, chunk_vectors)]
    for batch in _batches(chunk_rows, 250):
        await db.write(
            """
            UNWIND $rows AS row
            MERGE (c:Chunk {id: row.id})
            SET c.document_id = row.document_id, c.title = row.title, c.url = row.url,
                c.source = row.source, c.seq = row.seq, c.text = row.text
            WITH c, row
            CALL db.create.setNodeVectorProperty(c, 'embedding', row.embedding)
            """,
            {"rows": batch},
        )
    print(f"  load: {len(graph.documents)} documents, {len(chunks)} chunks")

    # Wait until the vector indexes have caught up.
    await db.write("CALL db.awaitIndexes(300)")
    print(f"  load: done in {time.time() - started:.0f}s")
