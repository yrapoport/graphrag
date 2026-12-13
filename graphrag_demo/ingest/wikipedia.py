"""Wikipedia (MediaWiki API): unstructured text.

Laureate biographies plus pages about key concepts and institutions. The text
is chunked for the vector store and fed to the LLM extractor for the dense
part of the graph. Wikipedia text is licensed CC BY-SA 4.0; every chunk keeps
its source URL for attribution.
"""

from __future__ import annotations

import re
import time
from urllib.parse import unquote

from ..config import get_settings
from .common import Chunk, Document, GraphBuilder, cached_json, chunk_text, get_with_retry, http_client, stable_hash

API = "https://en.wikipedia.org/w/api.php"

# Concept and institution pages that give the laureates' work context.
EXTRA_PAGES = [
    "Turing Award", "Deep learning", "Backpropagation", "Convolutional neural network",
    "Artificial neural network", "Reinforcement learning", "Temporal difference learning",
    "Bayesian network", "Public-key cryptography", "RSA (cryptosystem)",
    "Diffie–Hellman key exchange", "Zero-knowledge proof", "Relational model", "Relational database",
    "Unix", "C (programming language)", "World Wide Web", "Internet protocol suite",
    "Reduced instruction set computer", "Object-oriented programming", "Simula", "Smalltalk",
    "ALGOL 60", "Lisp (programming language)", "Fortran", "Dijkstra's algorithm", "Quicksort",
    "NP-completeness", "Computational complexity theory", "Graphical user interface",
    "Computer graphics", "Transformer (deep learning architecture)", "Generative adversarial network",
    "Bell Labs", "Xerox PARC", "Massachusetts Institute of Technology", "Stanford University",
    "University of Toronto", "Mila (research institute)", "Google DeepMind", "Meta AI",
]

STOP_SECTIONS = re.compile(
    r"^==+\s*(References|External links|See also|Further reading|Notes|Bibliography|"
    r"Selected publications|Publications|Works|Sources|Citations|Footnotes)\s*==+\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def _clean(text: str, max_chars: int) -> str:
    match = STOP_SECTIONS.search(text)
    if match:
        text = text[: match.start()]
    text = re.sub(r"^==+\s*(.*?)\s*==+\s*$", r"\n\1.\n", text, flags=re.MULTILINE)  # headings -> sentences
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text[:max_chars]


def _fetch(client, title: str) -> dict | None:
    response = get_with_retry(
        client,
        API,
        params={
            "action": "query", "format": "json", "formatversion": "2", "redirects": "1",
            "prop": "extracts|info", "explaintext": "1", "inprop": "url", "titles": title,
        },
    )
    pages = response.json().get("query", {}).get("pages", [])
    if not pages or pages[0].get("missing"):
        return None
    page = pages[0]
    return {"pageid": page["pageid"], "title": page["title"], "url": page["fullurl"], "text": page.get("extract", "")}


def scrape(titles: list[str], refresh: bool = False) -> list[dict]:
    pages: list[dict] = []
    with http_client() as client:
        for title in titles:
            def produce(title=title):
                time.sleep(0.2)
                return _fetch(client, title)

            page = cached_json(f"wikipedia/{stable_hash(title)}.json", produce, refresh)
            if page and page.get("text"):
                pages.append({**page, "requested": title})
    print(f"  wikipedia: {len(pages)} pages")
    return pages


def article_titles(laureate_articles: dict[str, str]) -> list[str]:
    titles = [unquote(t).replace("_", " ") for t in laureate_articles.values()]
    return titles + [t for t in EXTRA_PAGES if t not in titles]


def build(pages: list[dict], laureate_articles: dict[str, str], graph: GraphBuilder) -> None:
    max_chars = get_settings().ingest.wikipedia_max_chars
    title_to_entity = {unquote(t).replace("_", " "): eid for eid, t in laureate_articles.items()}
    for page in pages:
        doc_id = f"wiki:{page['pageid']}"
        text = _clean(page["text"], max_chars)
        chunks = [
            Chunk(id=f"{doc_id}#{i}", document_id=doc_id, title=page["title"], url=page["url"],
                  source="wikipedia", seq=i, text=piece)
            for i, piece in enumerate(chunk_text(text))
        ]
        graph.add_document(Document(id=doc_id, title=page["title"], url=page["url"], source="wikipedia"), chunks)
        # The biography's subject is linked to its article (lineage for Graph-First).
        entity_id = (
            title_to_entity.get(page.get("requested", ""))
            or title_to_entity.get(page["title"])
            or graph.resolve(page["title"])
        )
        if entity_id:
            graph.add_doc_to_entity(entity_id, doc_id)
