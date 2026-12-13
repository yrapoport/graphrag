"""Offline unit tests: no Neo4j, no network, no API key needed."""

from __future__ import annotations

import pytest

from graphrag_demo.config import load_settings
from graphrag_demo.db import is_read_only
from graphrag_demo.ingest.common import Entity, GraphBuilder, Relation, chunk_text, normalize_name, slug
from graphrag_demo.patterns import PATTERNS, clean_settings
from graphrag_demo.patterns.graph_first import Hop, _traversal_cypher


# ------------------------------------------------------------------ config
def test_config_defaults_without_file(tmp_path, monkeypatch):
    monkeypatch.delenv("GRAPHRAG_ANTHROPIC__API_KEY", raising=False)
    settings = load_settings(tmp_path / "missing.yaml")
    assert settings.neo4j.uri.startswith("bolt://")
    assert not settings.api_key_configured


def test_config_placeholder_key_is_not_configured(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("anthropic:\n  api_key: sk-ant-...\n")
    assert not load_settings(path).api_key_configured


def test_config_env_override(tmp_path, monkeypatch):
    path = tmp_path / "config.yaml"
    path.write_text("anthropic:\n  api_key: ''\n")
    monkeypatch.setenv("GRAPHRAG_ANTHROPIC__API_KEY", "sk-ant-test")
    monkeypatch.setenv("GRAPHRAG_NEO4J__PASSWORD", "secret")
    settings = load_settings(path)
    assert settings.api_key_configured
    assert settings.neo4j.password == "secret"


# ------------------------------------------------------------- cypher guard
@pytest.mark.parametrize(
    "cypher",
    [
        "MATCH (p:Person) RETURN count(p)",
        "MATCH (p:Person {name: 'Set theory'}) RETURN p.name",
        'MATCH (c:Concept) WHERE c.name CONTAINS "create" RETURN c',
        "MATCH (n) RETURN n.offset",
    ],
)
def test_read_only_cypher_allowed(cypher):
    assert is_read_only(cypher)


@pytest.mark.parametrize(
    "cypher",
    [
        "MATCH (n) DETACH DELETE n",
        "CREATE (n:Person {name: 'x'})",
        "MATCH (n) SET n.name = 'x'",
        "MERGE (n:Award {name: 'x'})",
        "LOAD CSV FROM 'file:///x' AS row RETURN row",
        "CALL apoc.periodic.iterate('x', 'y', {})",
        "match (n) remove n.name",
    ],
)
def test_write_cypher_blocked(cypher):
    assert not is_read_only(cypher)


# --------------------------------------------------------------- text utils
def test_normalize_name():
    assert normalize_name("Yann LeCun") == normalize_name("yann  lecun")
    assert normalize_name("Ole-Johan Dahl") == "ole johan dahl"
    assert normalize_name("Kurt Gödel") == "kurt godel"
    assert slug("Bell Labs, Inc.") == "bell-labs-inc"


def test_chunk_text_sizes_and_overlap():
    sentences = [f"Sentence number {i} talks about graphs and retrieval." for i in range(200)]
    chunks = chunk_text(" ".join(sentences), target=500)
    assert len(chunks) > 5
    assert all(len(c) < 900 for c in chunks)
    # one-sentence overlap: the last sentence of a chunk starts the next one
    last_sentence = chunks[0].rsplit(". ", 1)[-1].rstrip(".")
    assert chunks[1].startswith(last_sentence)


def test_chunk_text_short_text_single_chunk():
    assert chunk_text("Just one sentence.") == ["Just one sentence."]


# ------------------------------------------------------------ graph builder
def _builder() -> GraphBuilder:
    g = GraphBuilder()
    g.add_entity(Entity(id="wd:Q1", label="Person", name="Geoffrey Hinton", origin="wikidata"))
    g.add_entity(Entity(id="wd:Q2", label="Organization", name="University of Toronto", origin="wikidata"))
    return g


def test_builder_resolve_and_alias():
    g = _builder()
    assert g.resolve("geoffrey hinton") == "wd:Q1"
    assert g.resolve("Geoffrey Hinton", "Person") == "wd:Q1"
    assert g.resolve("Geoffrey Hinton", "Organization") is None
    g.add_alias("wd:Q1", "Geoffrey E. Hinton")
    assert g.resolve("Geoffrey E Hinton", "Person") == "wd:Q1"


def test_builder_relation_merge_prefers_metadata():
    g = _builder()
    g.add_relation(Relation("wd:Q1", "wd:Q2", "WORKED_AT", "llm", ["wiki:1"]))
    g.add_relation(Relation("wd:Q1", "wd:Q2", "WORKED_AT", "wikidata", ["wiki:2"]))
    (rel,) = g.relations.values()
    assert rel.origin == "wikidata"
    assert rel.source_document_ids == ["wiki:1", "wiki:2"]


def test_builder_drops_dangling_and_self_relations():
    g = _builder()
    g.add_relation(Relation("wd:Q1", "wd:Q404", "WORKED_AT", "llm"))
    g.add_relation(Relation("wd:Q1", "wd:Q1", "COLLABORATED_WITH", "llm"))
    assert not g.relations


# ----------------------------------------------------------------- patterns
def test_registry_order():
    assert list(PATTERNS) == [
        "text2cypher",
        "parallel_hybrid",
        "graph_first",
        "vector_first",
        "router",
        "agentic",
        "vector",
    ]


@pytest.mark.parametrize("pattern_id", list(PATTERNS))
def test_pattern_info_is_complete(pattern_id):
    info = PATTERNS[pattern_id].info.to_dict()
    assert info["name"] and info["columns"] and info["how_it_works"]
    assert info["samples"], "every pattern needs sample questions"
    stage_ids = [s["id"] for col in info["columns"] for s in col if s["kind"] != "spacer"]
    assert len(stage_ids) == len(set(stage_ids)), "stage ids must be unique"


def test_clean_settings_coerces_and_clamps():
    pattern = PATTERNS["agentic"]
    defaults = clean_settings(pattern, None)
    assert defaults == pattern.info.defaults()
    knob = next(k for k in pattern.info.knobs if k.type == "int")
    assert clean_settings(pattern, {knob.key: 10_000})[knob.key] == knob.max
    assert clean_settings(pattern, {knob.key: "abc"})[knob.key] == knob.default
    assert "unknown" not in clean_settings(pattern, {"unknown": 1})


def test_clean_settings_select_rejects_unknown_value():
    pattern = PATTERNS["router"]
    assert clean_settings(pattern, {"force_route": "drop_tables"})["force_route"] == pattern.info.defaults()["force_route"]


def test_traversal_cypher_directions():
    cypher = _traversal_cypher([Hop(relationship="WORKED_AT", direction="out"), Hop(relationship="WON", direction="in")])
    assert "(n)-[r1:WORKED_AT]->(x1)<-[r2:WON]-(x2)" in cypher
    assert "($dense OR r1.origin <> 'llm') AND ($dense OR r2.origin <> 'llm')" in cypher
    assert is_read_only(cypher)


def test_person_resolution_ignores_initials_and_middle_names():
    graph = GraphBuilder()
    graph.add_entity(Entity(id="wd:1", label="Person", name="Herbert Simon", origin="wikidata"))
    graph.add_entity(Entity(id="wd:2", label="Person", name="Martin Hellman", origin="wikidata"))
    graph.add_entity(Entity(id="wd:3", label="Person", name="H. Christopher Longuet-Higgins", origin="wikidata"))
    assert graph.resolve("Herbert A. Simon", "Person") == "wd:1"
    assert graph.resolve("Martin Edward Hellman") == "wd:2"
    assert graph.resolve("Christopher Longuet-Higgins", "Person") == "wd:3"
    assert graph.resolve("Herbert A. Simon", "Concept") is None
    # Ambiguous first + last name: refuse rather than guess.
    graph.add_entity(Entity(id="wd:4", label="Person", name="Herbert B. Simon", origin="wikidata"))
    assert graph.resolve("Herbert C. Simon", "Person") is None


def test_prune_orphans_keeps_connected_and_metadata_nodes():
    graph = GraphBuilder()
    graph.add_entity(Entity(id="wd:1", label="Person", name="Ron Rivest", origin="wikidata"))
    graph.add_entity(Entity(id="llm:a", label="Concept", name="RSA algorithm", origin="llm"))
    graph.add_entity(Entity(id="llm:b", label="Concept", name="RSA", origin="llm"))
    graph.add_entity(Entity(id="wd:2", label="Concept", name="Cryptography", origin="wikidata"))
    graph.add_relation(Relation("wd:1", "llm:a", "DEVELOPED", "llm"))
    assert graph.prune_orphans("llm") == 1
    assert set(graph.entities) == {"wd:1", "llm:a", "wd:2"}
    assert graph.resolve("RSA") is None


def test_reviewed_wrong_relations_are_rejected():
    from graphrag_demo.ingest.extract import Extraction, _apply

    graph = GraphBuilder()
    graph.add_entity(Entity(id="wd:1", label="Person", name="Whitfield Diffie", origin="wikidata"))
    graph.add_entity(Entity(id="wd:2", label="Person", name="Martin Edward Hellman", origin="wikidata"))
    extraction = Extraction.model_validate({
        "entities": [{"name": "Whitfield Diffie", "type": "Person", "description": ""},
                     {"name": "Martin Hellman", "type": "Person", "description": ""}],
        "relations": [{"source": "Whitfield Diffie", "type": "STUDENT_OF", "target": "Martin Hellman"},
                      {"source": "Whitfield Diffie", "type": "COLLABORATED_WITH", "target": "Martin Hellman"}],
    })
    assert _apply(graph, extraction, "wiki:1") == (1, 1)
    assert {r.type for r in graph.relations.values()} == {"COLLABORATED_WITH"}
