"""LLM information extraction: unstructured text -> entities and relationships.

The first pillar from the article ("Information Extraction"). To fight
ontology drift (Challenge 2) the schema is enforced with structured outputs:
entity types and relationship types are enums, so Claude cannot invent new
labels on the fly. Results are cached per text window, so re-running the
ingestion does not pay for the same extraction twice.
"""

from __future__ import annotations

import asyncio
import json
from typing import Literal

from pydantic import BaseModel, Field

from .. import llm
from ..config import get_settings
from ..ontology import LLM_LABELS, LLM_RELATIONSHIPS, RELATIONSHIPS, ontology_prompt
from .common import RAW_DIR, Entity, GraphBuilder, Relation, normalize_name, slug, stable_hash

EntityType = Literal[tuple(LLM_LABELS)]  # type: ignore[valid-type]
RelationType = Literal[tuple(LLM_RELATIONSHIPS)]  # type: ignore[valid-type]

# Extracted relationships that a human reviewed and found wrong. Prompt rules cannot catch every
# case, so known errors are rejected at build time (by the resolved entity names) and stay out of
# the graph on every re-extraction. Keep the reason next to each entry.
REJECTED_RELATIONS: dict[tuple[str, str, str], str] = {
    ("Whitfield Diffie", "STUDENT_OF", "Martin Edward Hellman"):
        "Diffie worked with Hellman at Stanford but never completed a doctorate; STUDENT_OF means doctoral advising.",
    ("Yann LeCun", "STUDENT_OF", "Geoffrey Hinton"):
        "LeCun was Hinton's postdoc in Toronto; his doctoral advisor was Maurice Milgram in Paris.",
}
_REJECTED = {(normalize_name(s), t, normalize_name(o)) for s, t, o in REJECTED_RELATIONS}

WINDOW_CHARS = 6000
CACHE_DIR = RAW_DIR / "extract"


class ExtractedEntity(BaseModel):
    name: str = Field(description="Full canonical name, e.g. 'Geoffrey Hinton', not 'Hinton' or 'he'.")
    type: EntityType
    description: str = Field(description="One short sentence describing the entity.")


class ExtractedRelation(BaseModel):
    source: str = Field(description="Name of the source entity, exactly as in the entities list.")
    type: RelationType
    target: str = Field(description="Name of the target entity, exactly as in the entities list.")


class Extraction(BaseModel):
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]


SYSTEM = f"""You build a knowledge graph about the history of computing and AI from encyclopedia text.

Use ONLY the following ontology. Never invent other entity or relationship types.

{ontology_prompt()}

Rules:
- Extract only facts that the text states explicitly.
- Use full canonical names. Resolve pronouns and surnames to the full name of the person they refer to.
- Every relation must connect two entities from your entities list, and the direction must match the ontology.
- STUDENT_OF is only for a doctoral (PhD) student and their doctoral advisor. Family ties (son, \
grandson, descendant), postdocs, mentors and colleagues are NOT STUDENT_OF.
- COLLABORATED_WITH only when the text says the two people worked or published together.
- Skip family relationships entirely: they are not in the ontology.
- Prefer specific, notable entities: skip vague ones such as "researchers" or "the university".
- Keep descriptions short (under 20 words)."""


def _windows(texts: list[str]) -> list[str]:
    windows, current = [], ""
    for text in texts:
        if current and len(current) + len(text) > WINDOW_CHARS:
            windows.append(current)
            current = ""
        current = f"{current}\n\n{text}" if current else text
    if current:
        windows.append(current)
    return windows


async def _extract_window(title: str, window: str, semaphore: asyncio.Semaphore) -> Extraction:
    model = get_settings().anthropic.fast_model
    key = stable_hash(model, SYSTEM, title, window)
    path = CACHE_DIR / f"{key}.json"
    if path.exists():
        return Extraction.model_validate_json(path.read_text())
    async with semaphore:
        result = await llm.structured(
            f"Article: {title}\n\nText:\n{window}",
            Extraction,
            system=SYSTEM,
            role="fast",
            max_tokens=8000,
            cache_system=True,
        )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json())
    return result


def _apply(graph: GraphBuilder, extraction: Extraction, doc_id: str) -> tuple[int, int]:
    """Resolve extracted names against the graph and add what is valid."""
    name_to_id: dict[str, str] = {}
    for item in extraction.entities:
        name = item.name.strip()
        if len(name) < 2:
            continue
        entity_id = graph.resolve(name, item.type)
        if not entity_id:
            entity_id = f"llm:{item.type.lower()}:{slug(name)}"
            graph.add_entity(Entity(id=entity_id, label=item.type, name=name, origin="llm",
                                    description=item.description, source_document_ids=[doc_id]))
        else:
            graph.add_doc_to_entity(entity_id, doc_id)
        name_to_id[name.lower()] = entity_id

    added = dropped = 0
    for rel in extraction.relations:
        source = name_to_id.get(rel.source.strip().lower()) or graph.resolve(rel.source)
        target = name_to_id.get(rel.target.strip().lower()) or graph.resolve(rel.target)
        expected_src, expected_dst, _ = RELATIONSHIPS[rel.type]
        if (
            not source or not target
            or graph.entities[source].label != expected_src
            or graph.entities[target].label != expected_dst
        ):
            dropped += 1  # wrong direction / unknown entity: refuse rather than corrupt the ontology
            continue
        key = (normalize_name(graph.entities[source].name), rel.type, normalize_name(graph.entities[target].name))
        if key in _REJECTED:
            dropped += 1  # reviewed and known to be wrong
            continue
        graph.add_relation(Relation(source, target, rel.type, "llm", [doc_id]))
        added += 1
    return added, dropped


async def extract_all(graph: GraphBuilder) -> None:
    by_doc: dict[str, list] = {}
    for chunk in graph.chunks.values():
        if chunk.source == "wikipedia":
            by_doc.setdefault(chunk.document_id, []).append(chunk)

    jobs = []
    for doc_id, chunks in by_doc.items():
        chunks.sort(key=lambda c: c.seq)
        # Chunks overlap by one sentence; windows are built from raw chunk text.
        for window in _windows([c.text for c in chunks]):
            jobs.append((doc_id, chunks[0].title, window))

    semaphore = asyncio.Semaphore(get_settings().ingest.extraction_concurrency)
    print(f"  extract: {len(jobs)} text windows from {len(by_doc)} articles")
    done = 0

    async def run(job):
        nonlocal done
        doc_id, title, window = job
        try:
            result = await _extract_window(title, window, semaphore)
        except llm.LLMError as exc:
            print(f"  extract: skipped a window of '{title}': {exc}")
            result = Extraction(entities=[], relations=[])
        done += 1
        if done % 25 == 0:
            print(f"  extract: {done}/{len(jobs)}")
        return doc_id, result

    results = await asyncio.gather(*(run(job) for job in jobs))
    added = dropped = 0
    for doc_id, extraction in results:  # applied in a stable order for reproducible ids
        a, d = _apply(graph, extraction, doc_id)
        added, dropped = added + a, dropped + d
    print(f"  extract: {added} relations added, {dropped} rejected (ontology check or reviewed corrections)")
    print(f"  extract: {graph.prune_orphans('llm')} extracted entities without any relationship dropped")


def dump_example(graph: GraphBuilder) -> str:
    sample = [r for r in graph.relations.values() if r.origin == "llm"][:5]
    return json.dumps(
        [(graph.entities[r.source].name, r.type, graph.entities[r.target].name) for r in sample], indent=1
    )
