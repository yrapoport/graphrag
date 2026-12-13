"""Pattern 1: Text-to-Cypher / Graph Query Generation.

The LLM acts strictly as a query translator: schema + few-shot examples in,
Cypher out. The query runs against Neo4j, errors are fed back for
self-correction, and a cheaper model turns the raw rows into prose.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from .. import db, llm
from ..retrieval import edge_map, extract_mentions, node_map, resolve_entities, strict_match
from ..trace import Tracer
from .base import Knob, Pattern, PatternInfo, Sample, Stage

FEW_SHOT = [
    ("How many Turing Award laureates are there?",
     "MATCH (p:Person)-[:WON]->(:Award {name: 'Turing Award'})\nRETURN count(DISTINCT p) AS laureates"),
    ("Who won the Turing Award in 2018?",
     "MATCH (p:Person)-[w:WON]->(:Award {name: 'Turing Award'})\nWHERE w.year = 2018\nRETURN p.name AS laureate"),
    ("Which organizations employed the most Turing laureates?",
     "MATCH (p:Person)-[:WON]->(:Award {name: 'Turing Award'})\nMATCH (p)-[:WORKED_AT]->(o:Organization)\n"
     "RETURN o.name AS organization, count(DISTINCT p) AS laureates\nORDER BY laureates DESC LIMIT 10"),
    ("What is the shortest academic-advisor chain between Donald Knuth and Alan Turing?",
     "MATCH (a:Person {name: 'Donald Knuth'}), (b:Person {name: 'Alan Turing'})\n"
     "MATCH path = shortestPath((a)-[:STUDENT_OF*..20]-(b))\nRETURN [n IN nodes(path) | n.name] AS chain"),
    ("At what age, on average, did laureates receive the Turing Award?",
     "MATCH (p:Person)-[w:WON]->(:Award {name: 'Turing Award'})\n"
     "WHERE p.birth_year IS NOT NULL AND w.year IS NOT NULL\nRETURN round(avg(w.year - p.birth_year), 1) AS average_age"),
    ("Which arXiv papers by Yann LeCun are about computer vision?",
     "MATCH (:Person {name: 'Yann LeCun'})-[:AUTHORED]->(paper:Paper)-[:HAS_TOPIC]->"
     "(:Concept {name: 'Computer Vision and Pattern Recognition'})\nRETURN paper.title AS title, paper.year AS year ORDER BY year"),
    ("Who were the doctoral students of Geoffrey Hinton?",
     "MATCH (s:Person)-[:STUDENT_OF]->(:Person {name: 'Geoffrey Hinton'})\nRETURN s.name AS student ORDER BY student"),
]


class CypherQuery(BaseModel):
    reasoning: str = Field(description="One or two sentences on how the query answers the question.")
    cypher: str = Field(description="A single read-only Cypher query.")


SYSTEM_TEMPLATE = """You translate questions into Cypher for a Neo4j knowledge graph about Turing Award laureates \
and the history of computing. Output one read-only query.

{schema}

Rules:
- Use only the labels, relationship types and properties in the schema above.
- Match entity names exactly as they would be stored (full names, e.g. 'Geoffrey Hinton').
- Read-only: never use CREATE, MERGE, SET, DELETE, REMOVE or CALL procedures.
- Return readable columns with aliases, and add LIMIT 50 unless the question needs aggregation over everything.
{examples}"""


def _examples_block(enabled: bool) -> str:
    if not enabled:
        return ""
    shots = "\n\n".join(f"Question: {q}\nCypher:\n{c}" for q, c in FEW_SHOT)
    return f"\nExamples:\n\n{shots}"


INFO = PatternInfo(
    id="text2cypher",
    number=1,
    name="Text-to-Cypher / Graph Query Generation",
    tagline="The LLM is a query translator, not a search engine.",
    summary=(
        "The most direct and deterministic approach. Claude receives the graph schema and translates the "
        "question into a Cypher query. The database returns exact facts, and a cheaper model phrases them."
    ),
    columns=[
        [Stage("query", "Question", "input")],
        [Stage("schema", "Schema injection", "logic", "Labels, relationship types and properties read from Neo4j"),
         Stage("hints", "Entity hints (optional)", "vector", "Vector Graph Search: map loose names to real node names")],
        [Stage("generate", "LLM query generator", "llm", "Claude writes Cypher, guided by few-shot examples")],
        [Stage("execute", "Graph database", "graph", "Run the Cypher in a read-only transaction"),
         Stage("correct", "Self-correction", "llm", "On a database error, feed the error back and retry")],
        [Stage("format", "LLM response formatter", "llm", "A fast, cheap model turns rows into prose")],
        [Stage("answer", "Answer", "output")],
    ],
    how_it_works=[
        {"title": "Schema injection", "text": "The schema is extracted from the graph database and placed in the system prompt."},
        {"title": "Few-shot prompting", "text": "Example questions with their optimal Cypher reduce syntax errors."},
        {"title": "Execution & fallback", "text": "The Cypher runs. If the database throws an error, the error is appended "
                                                 "to the prompt and the LLM fixes its query (a self-correction loop)."},
        {"title": "Formatting", "text": "A cheaper model (Claude Haiku) gets 'the user asked X, the database returned Y' "
                                        "and writes the reply."},
    ],
    pros=[
        {"title": "Zero-hallucination retrieval", "text": "Retrieval is deterministic, like SQL. The KG already holds the relationships."},
        {"title": "Aggregations", "text": "The only pattern that natively counts, averages and finds shortest paths."},
    ],
    cons=[
        {"title": "Brittleness", "text": "Ask for 'Hinton' when the node is 'Geoffrey Hinton' and a strict query returns nothing. "
                                         "Node embeddings (Vector Graph Search) mitigate this, but similarity is non-deterministic."},
        {"title": "No unstructured context", "text": "Only what is modelled as nodes and edges. It cannot return paragraphs of nuance."},
    ],
    when_to_use="Highly structured knowledge bases where answers depend on exact traversals, counts, aggregations or "
                "shortest paths, and users know the domain: HR, supply chain, financial transaction webs.",
    samples=[
        Sample("How many Turing Award laureates are there in the graph?", "strength", "Pure aggregation."),
        Sample("Which universities educated the most Turing Award laureates?", "strength", "Group-by and count over relationships."),
        Sample("What is the shortest advisor chain between E. Allen Emerson and Alonzo Church?", "strength",
               "Shortest path over STUDENT_OF edges: Emerson, Clarke, Constable, Kleene, Church."),
        Sample("At what average age did laureates win the Turing Award?", "strength", "Arithmetic over properties."),
        Sample("How many doctoral students did Martin Hellman supervise?", "weakness",
               "The node is stored under Wikidata's label 'Martin Edward Hellman'. The strict query matches nothing "
               "and confidently returns 0. Turn on 'Entity hints' and the count comes back right."),
        Sample("Why is Geoffrey Hinton considered a pioneer of deep learning?", "weakness",
               "The graph can list what he developed and which awards he won, but not the story behind them: "
               "the answer is a list of facts, not an explanation. Compare with Parallel Hybrid."),
    ],
    knobs=[
        Knob("few_shot", "Few-shot examples", "bool", True,
             "Include example question/Cypher pairs in the prompt. A strong model rarely needs them for syntax; "
             "they mainly pin down conventions (e.g. how a laureate is identified) and cost about 800 input tokens"),
        Knob("self_correction", "Self-correction loop", "bool", True,
             "Retry with the database error when a query fails (rare with a strong model, common with weaker ones)"),
        Knob("max_attempts", "Max attempts", "int", 3, "Query generation attempts with self-correction", 1, 5),
        Knob("entity_hints", "Entity hints (Vector Graph Search)", "bool", False,
             "Before generating Cypher, match names in the question to real node names via embeddings"),
    ],
)


def _all_zero(rows: list[dict[str, Any]]) -> bool:
    values = [v for row in rows for v in row.values()]
    return bool(values) and all(isinstance(v, (int, float)) and not isinstance(v, bool) and v == 0 for v in values)


async def _result_graph(rows: list[dict[str, Any]], extra_ids: list[str], cypher: str = "") -> tuple[list, list]:
    """Visualize a tabular result: find graph nodes named in the rows, plus the
    nodes the query itself names (so a count over a node still shows that node)."""
    names: list[str] = re.findall(r"'([^'\n]{2,100})'", cypher)

    def collect(value: Any) -> None:
        if isinstance(value, str) and 1 < len(value) < 120:
            names.append(value)
        elif isinstance(value, list):
            for v in value:
                collect(v)
        elif isinstance(value, dict):
            for v in value.values():
                collect(v)

    for row in rows[:40]:
        collect(row)
    matches = await strict_match(names[:60])
    ids = list({m["node"]["id"] for m in matches} | set(extra_ids))
    if not ids:
        return [], []
    data = await db.read(
        f"""
        MATCH (n) WHERE n.id IN $ids
        OPTIONAL MATCH (n)-[r]-(m) WHERE m.id IN $ids
        RETURN {node_map('n')} AS n, collect(DISTINCT {edge_map('r')}) AS rels
        """,
        {"ids": ids},
    )
    nodes = [row["n"] for row in data]
    edges = {e["id"]: e for row in data for e in row["rels"] if e and e.get("id")}
    return nodes, list(edges.values())


async def run(question: str, settings: dict[str, Any], tracer: Tracer) -> None:
    async with tracer.step("schema", "Schema injection") as step:
        schema = await db.graph_schema()
        step.add("text", schema, "Graph schema given to the LLM")
        step.summary = f"{schema.count(chr(10)) + 1} schema lines"

    hint_text, hint_ids = "", []
    if settings["entity_hints"]:
        async with tracer.step("hints", "Entity hints via Vector Graph Search") as step:
            mentions = await extract_mentions(question)
            matched, log = await resolve_entities(mentions, semantic_fallback=True)
            step.add("json", log, "Name matching")
            hint_ids = [n["id"] for n in matched]
            if matched:
                hint_text = "\n\nNodes in the graph that match names in the question (use these exact names):\n" + "\n".join(
                    f"- (:{n['label']} {{name: '{n['name']}'}})" for n in matched
                )
            step.summary = f"{len(matched)} matching nodes"

    system = SYSTEM_TEMPLATE.format(schema=schema, examples=_examples_block(settings["few_shot"]))
    attempts = int(settings["max_attempts"]) if settings["self_correction"] else 1
    messages: list[dict[str, Any]] = [{"role": "user", "content": f"Question: {question}{hint_text}"}]
    rows: list[dict[str, Any]] | None = None
    cypher = ""
    for attempt in range(1, attempts + 1):
        stage = "generate" if attempt == 1 else "correct"
        title = "LLM query generator" if attempt == 1 else f"Self-correction (attempt {attempt})"
        async with tracer.step(stage, title) as step:
            query = await llm.structured("", CypherQuery, system=system, role="main", messages=messages,
                                         max_tokens=4000, cache_system=True)
            cypher = query.cypher.strip()
            step.add("text", query.reasoning, "Reasoning")
            step.add("cypher", cypher)
        async with tracer.step("execute", "Execute on Neo4j") as step:
            step.add("cypher", cypher)
            try:
                rows = await db.run_llm_cypher(cypher)
                step.summary = f"{len(rows)} rows"
                step.add("json", rows[:50], "Raw result")
                if not rows:
                    step.add("text", "Empty result. A strict query returns nothing when names or labels do not "
                                     "match the data exactly (try the 'Entity hints' knob).", "Note")
                elif _all_zero(rows):
                    step.add("text", "Every number in the result is 0. A count over a name that does not match any "
                                     "node exactly also returns 0 (try the 'Entity hints' knob).", "Note")
                break
            except Exception as exc:  # syntax or runtime error from the database
                error = str(getattr(exc, "message", None) or exc).split("\n")[0][:500]
                step.add("error", error)
                step.summary = "query failed"
                messages += [
                    {"role": "assistant", "content": json.dumps(query.model_dump())},
                    {"role": "user", "content": f"The database returned an error:\n{error}\n\nFix the query."},
                ]
                rows = None

    nodes, edges = await _result_graph(rows or [], hint_ids, cypher)
    await tracer.graph(nodes, edges, focus=hint_ids)

    async with tracer.step("format", "LLM response formatter (fast model)") as step:
        if rows is None:
            prompt = (f"The user asked: {question}\nThe generated Cypher query failed on every attempt. "
                      f"Last query:\n{cypher}\nExplain briefly that the question could not be answered from the graph.")
        else:
            data = json.dumps(rows[:50], default=str, ensure_ascii=False)
            prompt = (f"The user asked: {question}\n\nThe graph database ran this Cypher:\n{cypher}\n\n"
                      f"and returned these rows (JSON):\n{data}\n\n"
                      "Write a short, friendly answer using only these rows. If the result is empty, say that "
                      "the graph returned no matching data.")
        step.add("text", prompt, "Formatter prompt")
        await llm.stream_answer(prompt, role="fast", max_tokens=2000)


PATTERN = Pattern(INFO, run)
