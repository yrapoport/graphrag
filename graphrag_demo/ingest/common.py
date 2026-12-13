"""Shared building blocks for ingestion: HTTP, caching, the in-memory graph."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import httpx

from ..config import ROOT, get_settings

RAW_DIR = ROOT / "data" / "raw"
SNAPSHOT_DIR = ROOT / "data" / "snapshot"


# ---------------------------------------------------------------------- HTTP
def http_client() -> httpx.Client:
    return httpx.Client(
        headers={"User-Agent": get_settings().ingest.user_agent},
        timeout=httpx.Timeout(150.0),
        follow_redirects=True,
    )


def get_with_retry(client: httpx.Client, url: str, params: dict | None = None, tries: int = 4) -> httpx.Response:
    delay = 2.0
    for attempt in range(tries):
        try:
            response = client.get(url, params=params)
        except httpx.TimeoutException:
            if attempt == tries - 1:
                raise
            time.sleep(delay)
            delay *= 2
            continue
        if response.status_code in (429, 500, 502, 503, 504) and attempt < tries - 1:
            wait = float(response.headers.get("retry-after", delay))
            time.sleep(min(wait, 30))
            delay *= 2
            continue
        response.raise_for_status()
        return response
    raise RuntimeError("unreachable")


def cached_json(name: str, producer, refresh: bool = False) -> Any:
    """Store raw scrape results under data/raw so reruns are cheap and polite."""
    path = RAW_DIR / name
    if path.exists() and not refresh:
        return json.loads(path.read_text())
    data = producer()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False))
    return data


def stable_hash(*parts: str) -> str:
    return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ text utils
def normalize_name(name: str) -> str:
    """Lower-case, strip accents and punctuation: 'Yann LeCun' == 'yann lecun'."""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(c for c in text if not unicodedata.combining(c))
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def person_key(name: str) -> str | None:
    """First and last name without initials or middle names: 'H. Christopher Longuet-Higgins'
    -> 'christopher higgins'. None for single-word names (too ambiguous)."""
    tokens = [t for t in normalize_name(name).split() if len(t) > 1]
    return f"{tokens[0]} {tokens[-1]}" if len(tokens) >= 2 else None


def slug(text: str) -> str:
    return normalize_name(text).replace(" ", "-")[:80]


# --------------------------------------------------------------- graph model
@dataclass
class Entity:
    id: str
    label: str
    name: str
    origin: str
    description: str = ""
    aliases: list[str] = field(default_factory=list)
    source_document_ids: list[str] = field(default_factory=list)
    props: dict[str, Any] = field(default_factory=dict)


@dataclass
class Relation:
    source: str
    target: str
    type: str
    origin: str
    source_document_ids: list[str] = field(default_factory=list)
    props: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.source, self.type, self.target)


@dataclass
class Document:
    id: str
    title: str
    url: str
    source: str


@dataclass
class Chunk:
    id: str
    document_id: str
    title: str
    url: str
    source: str
    seq: int
    text: str


class GraphBuilder:
    """Accumulates entities, relations, documents and chunks with de-duplication.

    Entity resolution is deliberately simple and deterministic: exact match on
    the normalized name or a known alias, then (for people only) a unique match
    on first and last name, so 'Herbert A. Simon' finds 'Herbert Simon'. Every element keeps the list of
    documents it was derived from (lineage, Challenge 3 in the article).
    """

    def __init__(self) -> None:
        self.entities: dict[str, Entity] = {}
        self.relations: dict[tuple[str, str, str], Relation] = {}
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self._by_name: dict[tuple[str, str], str] = {}  # (label, normalized name) -> id
        self._by_name_any: dict[str, str] = {}  # normalized name -> id (first wins)
        self._by_person_key: dict[str, set[str]] = {}  # "first last" -> person ids

    # entities
    def add_entity(self, entity: Entity) -> Entity:
        existing = self.entities.get(entity.id)
        if existing:
            existing.source_document_ids = _merge(existing.source_document_ids, entity.source_document_ids)
            existing.aliases = _merge(existing.aliases, entity.aliases)
            if not existing.description and entity.description:
                existing.description = entity.description
            for k, v in entity.props.items():
                existing.props.setdefault(k, v)
            return existing
        self.entities[entity.id] = entity
        for name in [entity.name, *entity.aliases]:
            key = normalize_name(name)
            if key:
                self._by_name.setdefault((entity.label, key), entity.id)
                self._by_name_any.setdefault(key, entity.id)
            self._index_person(entity, name)
        return entity

    def _index_person(self, entity: Entity, name: str) -> None:
        pkey = person_key(name) if entity.label == "Person" else None
        if pkey:
            self._by_person_key.setdefault(pkey, set()).add(entity.id)

    def add_alias(self, entity_id: str, alias: str) -> None:
        entity = self.entities.get(entity_id)
        key = normalize_name(alias)
        if not entity or not key:
            return
        if alias not in entity.aliases:
            entity.aliases.append(alias)
        self._by_name.setdefault((entity.label, key), entity_id)
        self._by_name_any.setdefault(key, entity_id)
        self._index_person(entity, alias)

    def resolve(self, name: str, label: str | None = None) -> str | None:
        key = normalize_name(name)
        if label:
            found = self._by_name.get((label, key))
            if found:
                return found
            # Allow a cross-label hit only when the label agrees.
            other = self._by_name_any.get(key)
            if other and self.entities[other].label == label:
                return other
            return self._resolve_person(name) if label == "Person" else None
        return self._by_name_any.get(key) or self._resolve_person(name)

    def _resolve_person(self, name: str) -> str | None:
        """'Martin Edward Hellman' -> 'Martin Hellman', only when exactly one person matches."""
        pkey = person_key(name)
        candidates = self._by_person_key.get(pkey, set()) if pkey else set()
        return next(iter(candidates)) if len(candidates) == 1 else None

    def prune_orphans(self, origin: str = "llm") -> int:
        """Drop entities of one origin that ended up with no relationship. An isolated
        LLM-extracted node only adds noise: it can win an exact name match over a
        connected node ('RSA' vs 'RSA algorithm') and then lead nowhere."""
        connected = {r.source for r in self.relations.values()} | {r.target for r in self.relations.values()}
        orphans = [eid for eid, e in self.entities.items() if e.origin == origin and eid not in connected]
        for eid in orphans:
            del self.entities[eid]
        removed = set(orphans)
        self._by_name = {k: v for k, v in self._by_name.items() if v not in removed}
        self._by_name_any = {k: v for k, v in self._by_name_any.items() if v not in removed}
        self._by_person_key = {k: ids - removed for k, ids in self._by_person_key.items()}
        return len(orphans)

    def add_doc_to_entity(self, entity_id: str, document_id: str) -> None:
        entity = self.entities.get(entity_id)
        if entity and document_id not in entity.source_document_ids:
            entity.source_document_ids.append(document_id)

    # relations
    def add_relation(self, rel: Relation) -> None:
        if rel.source not in self.entities or rel.target not in self.entities or rel.source == rel.target:
            return
        existing = self.relations.get(rel.key)
        if existing:
            existing.source_document_ids = _merge(existing.source_document_ids, rel.source_document_ids)
            # Metadata (wikidata/arxiv) is authoritative over LLM extraction.
            if existing.origin == "llm" and rel.origin != "llm":
                existing.origin = rel.origin
            for k, v in rel.props.items():
                existing.props.setdefault(k, v)
            return
        self.relations[rel.key] = rel

    # documents
    def add_document(self, doc: Document, chunks: Iterable[Chunk]) -> None:
        self.documents[doc.id] = doc
        for chunk in chunks:
            self.chunks[chunk.id] = chunk

    # persistence
    def save(self, directory: Path = SNAPSHOT_DIR) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        _write_jsonl(directory / "entities.jsonl.gz", (asdict(e) for e in self.entities.values()))
        _write_jsonl(directory / "relations.jsonl.gz", (asdict(r) for r in self.relations.values()))
        _write_jsonl(directory / "documents.jsonl.gz", (asdict(d) for d in self.documents.values()))
        _write_jsonl(directory / "chunks.jsonl.gz", (asdict(c) for c in self.chunks.values()))

    @classmethod
    def load(cls, directory: Path = SNAPSHOT_DIR) -> "GraphBuilder":
        builder = cls()
        for row in _read_jsonl(directory / "entities.jsonl.gz"):
            builder.add_entity(Entity(**row))
        for row in _read_jsonl(directory / "relations.jsonl.gz"):
            builder.add_relation(Relation(**row))
        for row in _read_jsonl(directory / "documents.jsonl.gz"):
            builder.documents[row["id"]] = Document(**row)
        for row in _read_jsonl(directory / "chunks.jsonl.gz"):
            builder.chunks[row["id"]] = Chunk(**row)
        return builder

    def summary(self) -> str:
        by_label: dict[str, int] = {}
        for e in self.entities.values():
            by_label[e.label] = by_label.get(e.label, 0) + 1
        by_origin: dict[str, int] = {}
        for r in self.relations.values():
            by_origin[r.origin] = by_origin.get(r.origin, 0) + 1
        return (
            f"entities={len(self.entities)} {by_label} | relations={len(self.relations)} {by_origin} | "
            f"documents={len(self.documents)} chunks={len(self.chunks)}"
        )


def _merge(a: list[str], b: list[str]) -> list[str]:
    out = list(a)
    for item in b:
        if item not in out:
            out.append(item)
    return out


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    # mtime=0 keeps the files byte-identical when the content has not changed (clean git diffs).
    with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
        for row in rows:
            gz.write((json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"))


def _read_jsonl(path: Path) -> Iterable[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


# ------------------------------------------------------------------- chunking
def chunk_text(text: str, target: int = 1100, overlap_sentences: int = 1) -> list[str]:
    """Paragraph-aware chunking with a one-sentence overlap between chunks."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    sentences: list[str] = []
    for paragraph in paragraphs:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", paragraph)
        sentences.extend(s.strip() for s in parts if s.strip())
        sentences.append("\n")  # paragraph marker
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for sentence in sentences:
        if sentence == "\n":
            continue
        if length + len(sentence) > target and current:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            length = sum(len(s) for s in current)
        current.append(sentence)
        length += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return [c for c in chunks if len(c) > 80] or chunks
