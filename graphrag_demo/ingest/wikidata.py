"""Wikidata (SPARQL): clean, structured facts about Turing Award laureates.

No LLM is involved here. This is the deterministic backbone of the graph that
Text-to-Cypher (Pattern 1) queries: who won what and when, where people
studied and worked, who advised whom.
"""

from __future__ import annotations

import shutil
import textwrap
import time

from .common import Entity, GraphBuilder, Relation, cached_json, get_with_retry, http_client, stable_hash, RAW_DIR

ENDPOINT = "https://query.wikidata.org/sparql"
TURING_AWARD = "Q185667"
MAX_ADVISOR_DEPTH = 12


def _sparql(client, query: str) -> list[dict]:
    """Run one query. Each result is cached on its own, so an interrupted
    scrape resumes where it stopped instead of re-asking the public endpoint."""
    query = textwrap.dedent(query).strip()

    def produce() -> list[dict]:
        started = time.time()
        for attempt in range(4):
            response = get_with_retry(client, ENDPOINT, params={"query": query, "format": "json"})
            try:
                rows = response.json()["results"]["bindings"]
                break
            except ValueError:
                # The endpoint streams results and cuts the body off when the query
                # hits its server-side timeout; the next attempt is usually faster.
                if attempt == 3:
                    raise
                print("  wikidata: truncated response, retrying")
                time.sleep(5 * (attempt + 1))
        print(f"  wikidata: {len(rows)} rows in {time.time() - started:.1f}s")
        time.sleep(1.0)  # be polite to the public endpoint
        return rows

    return cached_json(f"wikidata/{stable_hash(query)}.json", produce)


def _qid(uri: str) -> str:
    return uri.rsplit("/", 1)[-1]


def _val(row: dict, key: str) -> str | None:
    return row[key]["value"] if key in row else None


def _values(qids: list[str]) -> str:
    return " ".join(f"wd:{q}" for q in qids)


def scrape(refresh: bool = False) -> dict:
    """Run all SPARQL queries; results are cached under data/raw/wikidata/."""

    def produce() -> dict:
        with http_client() as client:
            laureates = _sparql(
                client,
                f"""
                SELECT ?p ?pLabel ?pDescription ?date ?article ?birth ?death WHERE {{
                  ?p p:P166 ?st . ?st ps:P166 wd:{TURING_AWARD} .
                  OPTIONAL {{ ?st pq:P585 ?date }}
                  OPTIONAL {{ ?p wdt:P569 ?birth }}
                  OPTIONAL {{ ?p wdt:P570 ?death }}
                  OPTIONAL {{ ?article schema:about ?p ; schema:isPartOf <https://en.wikipedia.org/> }}
                  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
                }}""",
            )
            qids = sorted({_qid(r["p"]["value"]) for r in laureates})
            values = _values(qids)

            facts = {}
            for prop in ("P108", "P69", "P27", "P101"):
                facts[prop] = _sparql(
                    client,
                    f"""
                    SELECT ?p ?o ?oLabel ?oDescription WHERE {{
                      VALUES ?p {{ {values} }}
                      ?p wdt:{prop} ?o .
                      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
                    }}""",
                )
            awards = _sparql(
                client,
                f"""
                SELECT ?p ?o ?oLabel ?oDescription ?date WHERE {{
                  VALUES ?p {{ {values} }}
                  ?p p:P166 ?st . ?st ps:P166 ?o .
                  OPTIONAL {{ ?st pq:P585 ?date }}
                  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
                }}""",
            )
            # Academic genealogy: walk advisor chains upwards level by level
            # (a transitive property path is too slow on the public endpoint) ...
            advisors: list[dict] = []
            frontier, seen = list(qids), set(qids)
            for _ in range(MAX_ADVISOR_DEPTH):
                if not frontier:
                    break
                rows = _sparql(
                    client,
                    f"""
                    SELECT DISTINCT ?x ?xLabel ?xDescription ?y ?yLabel ?yDescription WHERE {{
                      VALUES ?x {{ {_values(frontier)} }}
                      ?x wdt:P184 ?y .
                      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
                    }}""",
                )
                advisors.extend(rows)
                frontier = sorted({_qid(r["y"]["value"]) for r in rows} - seen)
                seen.update(frontier)
            # ... and direct doctoral students of laureates (one level down).
            students = _sparql(
                client,
                f"""
                SELECT DISTINCT ?s ?sLabel ?sDescription ?l WHERE {{
                  VALUES ?l {{ {values} }}
                  {{ ?s wdt:P184 ?l }} UNION {{ ?l wdt:P185 ?s }}
                  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
                }}""",
            )
            aliases = _sparql(
                client,
                f"""
                SELECT ?p ?alias WHERE {{
                  VALUES ?p {{ {values} }}
                  ?p skos:altLabel ?alias . FILTER(LANG(?alias) = "en")
                }}""",
            )
            org_qids = sorted({_qid(r["o"]["value"]) for prop in ("P108", "P69") for r in facts[prop]})
            org_country = _sparql(
                client,
                f"""
                SELECT ?o ?c ?cLabel WHERE {{
                  VALUES ?o {{ {_values(org_qids)} }}
                  ?o wdt:P17 ?c .
                  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
                }}""",
            )
        return {
            "laureates": laureates,
            "facts": facts,
            "awards": awards,
            "advisors": advisors,
            "students": students,
            "aliases": aliases,
            "org_country": org_country,
        }

    if refresh:
        shutil.rmtree(RAW_DIR / "wikidata", ignore_errors=True)
    return produce()


def _is_unlabeled(label: str | None, qid: str) -> bool:
    # Wikidata returns the QID itself when an item has no English label.
    return not label or label == qid


def build(raw: dict, graph: GraphBuilder) -> dict[str, str]:
    """Add Wikidata facts to the graph. Returns {laureate qid: wikipedia title}."""
    articles: dict[str, str] = {}

    def person(qid: str, name: str, description: str = "", **props) -> str:
        eid = f"wd:{qid}"
        graph.add_entity(Entity(id=eid, label="Person", name=name, origin="wikidata", description=description or "", props=props))
        return eid

    def thing(qid: str, label: str, name: str, description: str = "") -> str:
        eid = f"wd:{qid}"
        graph.add_entity(Entity(id=eid, label=label, name=name, origin="wikidata", description=description or ""))
        return eid

    award_id = thing(TURING_AWARD, "Award", "Turing Award", "Annual prize of the ACM, often called the Nobel Prize of computing")
    for alias in ("A.M. Turing Award", "A. M. Turing Award", "ACM Turing Award", "ACM A.M. Turing Award",
                  "ACM A. M. Turing Award"):
        graph.add_alias(award_id, alias)  # so LLM-extracted mentions merge into this node

    for row in raw["laureates"]:
        qid = _qid(row["p"]["value"])
        name = _val(row, "pLabel")
        if _is_unlabeled(name, qid):
            continue
        props = {"turing_laureate": True}
        if _val(row, "birth"):
            props["birth_year"] = int(_val(row, "birth")[:4])
        if _val(row, "death"):
            props["death_year"] = int(_val(row, "death")[:4])
        eid = person(qid, name, _val(row, "pDescription") or "", **props)
        year = int(_val(row, "date")[:4]) if _val(row, "date") else None
        graph.add_relation(Relation(eid, award_id, "WON", "wikidata", props={"year": year} if year else {}))
        article = _val(row, "article")
        if article:
            articles[eid] = article.rsplit("/wiki/", 1)[-1]

    for row in raw["aliases"]:
        eid = f"wd:{_qid(row['p']['value'])}"
        graph.add_alias(eid, row["alias"]["value"])

    mapping = {"P108": ("WORKED_AT", "Organization"), "P69": ("EDUCATED_AT", "Organization"),
               "P27": ("CITIZEN_OF", "Country"), "P101": ("WORKS_ON", "Concept")}
    for prop, rows in raw["facts"].items():
        rel_type, label = mapping[prop]
        for row in rows:
            source = f"wd:{_qid(row['p']['value'])}"
            qid = _qid(row["o"]["value"])
            name = _val(row, "oLabel")
            if source not in graph.entities or _is_unlabeled(name, qid):
                continue
            target = thing(qid, label, name, _val(row, "oDescription") or "")
            graph.add_relation(Relation(source, target, rel_type, "wikidata"))

    for row in raw["awards"]:
        source = f"wd:{_qid(row['p']['value'])}"
        qid = _qid(row["o"]["value"])
        name = _val(row, "oLabel")
        if source not in graph.entities or _is_unlabeled(name, qid):
            continue
        target = thing(qid, "Award", name, _val(row, "oDescription") or "")
        year = int(_val(row, "date")[:4]) if _val(row, "date") else None
        graph.add_relation(Relation(source, target, "WON", "wikidata", props={"year": year} if year else {}))

    for row in raw["advisors"]:
        x, y = _qid(row["x"]["value"]), _qid(row["y"]["value"])
        if _is_unlabeled(_val(row, "xLabel"), x) or _is_unlabeled(_val(row, "yLabel"), y):
            continue
        student = person(x, _val(row, "xLabel"), _val(row, "xDescription") or "")
        advisor = person(y, _val(row, "yLabel"), _val(row, "yDescription") or "")
        graph.add_relation(Relation(student, advisor, "STUDENT_OF", "wikidata"))

    for row in raw["students"]:
        s, laureate = _qid(row["s"]["value"]), f"wd:{_qid(row['l']['value'])}"
        if _is_unlabeled(_val(row, "sLabel"), s) or laureate not in graph.entities:
            continue
        student = person(s, _val(row, "sLabel"), _val(row, "sDescription") or "")
        graph.add_relation(Relation(student, laureate, "STUDENT_OF", "wikidata"))

    for row in raw["org_country"]:
        org = f"wd:{_qid(row['o']['value'])}"
        qid = _qid(row["c"]["value"])
        if org not in graph.entities or _is_unlabeled(_val(row, "cLabel"), qid):
            continue
        country = thing(qid, "Country", _val(row, "cLabel"))
        graph.add_relation(Relation(org, country, "LOCATED_IN", "wikidata"))

    return articles
