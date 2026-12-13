"""arXiv API: paper abstracts by Turing laureates who publish there.

The graph part here is *sparse* and needs no LLM at all: papers, authors and
subject categories come straight from the metadata. This is the "Sparse Graph
Architecture" corollary of Pattern 3: a cheap skeletal graph that is only used
as a coarse filter before vector search.
"""

from __future__ import annotations

import time
import xml.etree.ElementTree as ET

from ..config import get_settings
from .common import (
    Chunk, Document, Entity, GraphBuilder, Relation, cached_json, get_with_retry, http_client,
    normalize_name, slug, stable_hash,
)

API = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

# Laureates with a substantial arXiv presence.
AUTHORS = [
    "Yoshua Bengio", "Geoffrey Hinton", "Yann LeCun", "Richard S. Sutton", "Andrew G. Barto",
    "Judea Pearl", "Avi Wigderson", "Leslie Valiant", "Adi Shamir", "Shafi Goldwasser",
]

CATEGORY_NAMES = {
    "cs.LG": "Machine Learning", "stat.ML": "Machine Learning (Statistics)", "cs.AI": "Artificial Intelligence",
    "cs.CL": "Computation and Language", "cs.CV": "Computer Vision and Pattern Recognition",
    "cs.NE": "Neural and Evolutionary Computing", "cs.CC": "Computational Complexity",
    "cs.CR": "Cryptography and Security", "cs.DS": "Data Structures and Algorithms",
    "cs.IT": "Information Theory", "math.IT": "Information Theory", "cs.RO": "Robotics",
    "cs.SY": "Systems and Control", "eess.SY": "Systems and Control", "q-bio.NC": "Neurons and Cognition",
    "cs.DM": "Discrete Mathematics", "math.CO": "Combinatorics", "quant-ph": "Quantum Physics",
    "cs.GT": "Computer Science and Game Theory", "stat.ME": "Statistics Methodology",
    "cs.CY": "Computers and Society", "cs.MA": "Multiagent Systems", "cs.SI": "Social and Information Networks",
    "cs.DC": "Distributed, Parallel, and Cluster Computing", "cs.LO": "Logic in Computer Science",
    "math.ST": "Statistics Theory", "stat.TH": "Statistics Theory", "math.PR": "Probability",
    "cs.HC": "Human-Computer Interaction", "cs.IR": "Information Retrieval", "cs.SD": "Sound",
    "physics.soc-ph": "Physics and Society", "econ.EM": "Econometrics",
}


def _parse(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    papers = []
    for entry in root.findall("a:entry", NS):
        arxiv_id = entry.findtext("a:id", default="", namespaces=NS).rsplit("/abs/", 1)[-1]
        base_id = arxiv_id.rsplit("v", 1)[0] if "v" in arxiv_id else arxiv_id
        papers.append({
            "id": base_id,
            "title": " ".join(entry.findtext("a:title", default="", namespaces=NS).split()),
            "abstract": " ".join(entry.findtext("a:summary", default="", namespaces=NS).split()),
            "published": entry.findtext("a:published", default="", namespaces=NS)[:10],
            "authors": [a.findtext("a:name", default="", namespaces=NS) for a in entry.findall("a:author", NS)],
            "categories": [c.get("term") for c in entry.findall("a:category", NS)],
            "url": f"https://arxiv.org/abs/{base_id}",
        })
    return papers


def scrape(refresh: bool = False) -> list[dict]:
    per_author = get_settings().ingest.arxiv_max_per_author
    papers: dict[str, dict] = {}
    with http_client() as client:
        for author in AUTHORS:
            def produce(author=author):
                response = get_with_retry(client, API, params={
                    "search_query": f'au:"{author}"', "max_results": per_author, "sortBy": "relevance",
                })
                time.sleep(3.0)  # arXiv asks for at most one request every 3 seconds
                return _parse(response.text)

            for paper in cached_json(f"arxiv/{stable_hash(author, str(per_author))}.json", produce, refresh):
                papers.setdefault(paper["id"], paper)
    print(f"  arxiv: {len(papers)} papers")
    return list(papers.values())


def build(papers: list[dict], graph: GraphBuilder) -> None:
    # Map arXiv author strings to laureate entities from Wikidata.
    laureates = {e.id: e for e in graph.entities.values() if e.props.get("turing_laureate")}
    by_name: dict[str, str] = {}
    for eid, entity in laureates.items():
        for name in [entity.name, *entity.aliases]:
            by_name[normalize_name(name)] = eid
    for author in AUTHORS:
        eid = graph.resolve(author, "Person")
        if eid:
            by_name[normalize_name(author)] = eid

    for paper in papers:
        doc_id = f"arxiv:{paper['id']}"
        year = int(paper["published"][:4]) if paper["published"] else None
        graph.add_document(
            Document(id=doc_id, title=paper["title"], url=paper["url"], source="arxiv"),
            [Chunk(id=f"{doc_id}#0", document_id=doc_id, title=paper["title"], url=paper["url"],
                   source="arxiv", seq=0, text=f"{paper['title']}. {paper['abstract']}")],
        )
        paper_id = f"paper:{paper['id']}"
        graph.add_entity(Entity(
            id=paper_id, label="Paper", name=paper["title"], origin="arxiv",
            source_document_ids=[doc_id],
            props={"arxiv_id": paper["id"], "published": paper["published"], "year": year, "url": paper["url"]},
        ))
        for author in paper["authors"]:
            key = normalize_name(author)
            author_id = by_name.get(key) or graph.resolve(author, "Person")
            if not author_id:
                author_id = f"arxiv:person:{slug(author)}"
                graph.add_entity(Entity(id=author_id, label="Person", name=author, origin="arxiv",
                                        description="arXiv co-author"))
            graph.add_doc_to_entity(author_id, doc_id)
            graph.add_relation(Relation(author_id, paper_id, "AUTHORED", "arxiv", [doc_id]))
        for code in paper["categories"]:
            name = CATEGORY_NAMES.get(code)
            if not name:
                continue
            topic_id = f"arxiv:category:{slug(name)}"
            graph.add_entity(Entity(id=topic_id, label="Concept", name=name, origin="arxiv",
                                    description=f"arXiv subject category {code}", props={"arxiv_category": code}))
            graph.add_relation(Relation(paper_id, topic_id, "HAS_TOPIC", "arxiv", [doc_id]))
