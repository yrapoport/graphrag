"""The knowledge-graph ontology.

The article (Challenge 2, "Ontology Drift") recommends a minimal, rigid
ontology that the LLM is not allowed to extend on the fly. This module is the
single source of truth for it: the ingestion prompt, the structured-output
schema, the loader and the Text-to-Cypher schema all read from here.

Domain: Turing Award laureates and the history of computing / AI.
"""

from __future__ import annotations

ENTITY_LABELS: dict[str, str] = {
    "Person": "A human: a researcher, engineer, founder, advisor or student.",
    "Organization": "A university, company, research lab, institute or government body.",
    "Award": "A prize, medal or honour (e.g. Turing Award, Nobel Prize).",
    "Concept": "A research field, technique, algorithm, technology, programming language or system.",
    "Country": "A sovereign country.",
    "Paper": "A research paper from arXiv.",
}

# name -> (source label, target label, description)
RELATIONSHIPS: dict[str, tuple[str, str, str]] = {
    "WON": ("Person", "Award", "Person received an award. Property: year (int)."),
    "WORKED_AT": ("Person", "Organization", "Person was employed by / worked at an organization."),
    "EDUCATED_AT": ("Person", "Organization", "Person studied at an organization."),
    "STUDENT_OF": ("Person", "Person", "Doctoral student -> doctoral advisor."),
    "CITIZEN_OF": ("Person", "Country", "Person is a citizen of a country."),
    "WORKS_ON": ("Person", "Concept", "Person works in a field or on a topic."),
    "DEVELOPED": ("Person", "Concept", "Person invented, created or co-developed a concept or system."),
    "COLLABORATED_WITH": ("Person", "Person", "Two people worked together."),
    "FOUNDED": ("Person", "Organization", "Person founded or co-founded an organization."),
    "INFLUENCED": ("Concept", "Concept", "One concept influenced or enabled another."),
    "PART_OF": ("Concept", "Concept", "A concept is a sub-field or component of another."),
    "LOCATED_IN": ("Organization", "Country", "Organization is based in a country."),
    "AUTHORED": ("Person", "Paper", "Person is an author of a paper."),
    "HAS_TOPIC": ("Paper", "Concept", "Paper belongs to an arXiv subject category."),
}

# Relationship types the LLM may produce during extraction from free text.
# (AUTHORED / HAS_TOPIC come only from arXiv metadata.)
LLM_RELATIONSHIPS = [r for r in RELATIONSHIPS if r not in {"AUTHORED", "HAS_TOPIC"}]
LLM_LABELS = [label for label in ENTITY_LABELS if label != "Paper"]

# Where a node or relationship came from. Every element of the graph carries
# this as an ``origin`` property, which powers the "Sparse Graph" toggle:
# metadata-only edges (wikidata, arxiv) vs dense LLM-extracted edges (llm).
ORIGINS = ("wikidata", "arxiv", "llm")


def ontology_prompt() -> str:
    labels = "\n".join(f"- {name}: {desc}" for name, desc in ENTITY_LABELS.items() if name in LLM_LABELS)
    rels = "\n".join(
        f"- ({src})-[:{name}]->({dst}): {desc}" for name, (src, dst, desc) in RELATIONSHIPS.items() if name in LLM_RELATIONSHIPS
    )
    return f"Entity types:\n{labels}\n\nRelationship types:\n{rels}"
