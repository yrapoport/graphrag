"""Ingestion CLI.

    python -m graphrag_demo.ingest all        # scrape -> extract (LLM) -> snapshot -> load
    python -m graphrag_demo.ingest all --no-llm   # sparse graph only, no API key needed
    python -m graphrag_demo.ingest load       # load the committed snapshot into Neo4j

Scraped raw data is cached under data/raw/, the resulting graph is written to
data/snapshot/ (small gzipped JSON lines, embeddings are recomputed on load).
"""

from __future__ import annotations

import argparse
import asyncio
import sys

from .. import db, llm
from ..config import get_settings
from . import arxiv, extract, load, wikidata, wikipedia
from .common import SNAPSHOT_DIR, GraphBuilder


async def build_graph(refresh: bool, use_llm: bool) -> GraphBuilder:
    graph = GraphBuilder()
    print("[1/4] Wikidata: structured facts about Turing Award laureates")
    articles = wikidata.build(wikidata.scrape(refresh), graph)
    print("[2/4] Wikipedia: biographies and concept pages")
    pages = wikipedia.scrape(wikipedia.article_titles(articles), refresh)
    wikipedia.build(pages, articles, graph)
    print("[3/4] arXiv: paper abstracts (sparse metadata graph)")
    arxiv.build(arxiv.scrape(refresh), graph)
    if use_llm:
        print("[4/4] Claude: entity and relationship extraction from Wikipedia text")
        if not get_settings().api_key_configured:
            sys.exit("No API key in config.yaml. Add one, or run with --no-llm for a metadata-only graph.")
        await extract.extract_all(graph)
        for model, usage in llm.USAGE.items():
            print(f"  usage {model}: {usage}")
    else:
        print("[4/4] Skipping LLM extraction (--no-llm)")
    print("  graph:", graph.summary())
    return graph


async def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m graphrag_demo.ingest", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["all", "build", "load"],
                        help="all: build + load; build: scrape/extract and write the snapshot; load: snapshot -> Neo4j")
    parser.add_argument("--refresh", action="store_true", help="ignore cached raw data and scrape again")
    parser.add_argument("--no-llm", action="store_true", help="skip LLM extraction (sparse graph only)")
    args = parser.parse_args()

    try:
        if args.command in ("all", "build"):
            graph = await build_graph(args.refresh, not args.no_llm)
            graph.save()
            print(f"  snapshot written to {SNAPSHOT_DIR}")
        else:
            if not (SNAPSHOT_DIR / "entities.jsonl.gz").exists():
                sys.exit("No snapshot found. Run `python -m graphrag_demo.ingest all` first.")
            graph = GraphBuilder.load()
            print("  snapshot:", graph.summary())

        if args.command in ("all", "load"):
            if not await db.ping():
                sys.exit("Cannot reach Neo4j. Start it with `docker compose up -d` and check config.yaml.")
            print("Loading into Neo4j")
            await load.load(graph)
    finally:
        await db.close()


if __name__ == "__main__":
    asyncio.run(main())
