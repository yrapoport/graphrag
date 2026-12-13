# GraphRAG Patterns Explorer

An interactive, runnable companion to the article
[GraphRAG: A Practitioner's Guide to 6 Advanced Architectural Patterns](https://towardsdatascience.com/graphrag-a-practitioners-guide-to-6-advanced-architectural-patterns/)
(Partha Sarkar, Towards Data Science).

Each of the six patterns is implemented as a real retrieval pipeline over one shared knowledge
graph, so you can ask the same question with different patterns and see how they behave.
The web app explains every pattern, animates its pipeline while it runs, shows a step-by-step
trace (generated Cypher, retrieved chunks, triples, token counts, timings) and highlights the
retrieved subgraph on a live graph view.

![Pipeline, chat and graph view](docs/screenshot.png)

## The patterns

| # | Pattern | Flow in this demo |
|---|---|---|
| 1 | **Text-to-Cypher / Graph Query Generation** | schema injection + few-shot examples, Claude writes Cypher, read-only execution, self-correction loop on errors, cheap formatter model |
| 2 | **Parallel Hybrid RAG (Vector + Graph)** | vector search and graph retrieval run concurrently (entity extraction, strict match with Semantic Graph Search fallback, 1 to 2 hop ego graph), then context assembly |
| 3 | **Sequential Hybrid (Graph-First)** | entry nodes, LLM traversal plan, deterministic graph traversal, `source_document_ids` become a filter for vector search, global fallback. Toggle dense vs sparse graph for the article's "Sparse Graph" corollary |
| 4 | **Sequential Hybrid (Vector-First)** | semantic search, entity grounding of the retrieved chunks, node linking, capped graph expansion |
| 5 | **The Adaptive Router Agent** | a fast model classifies the question and dispatches to one of the pipelines above (you can force a route to see a wrong decision) |
| 6 | **Agentic GraphRAG** | a ReAct loop with `find_nodes`, `get_neighbors`, `query_graph`, `search_documents` and a scratchpad tool, with a step budget |
| B | Vector-Only RAG | baseline for comparison |

Every pattern page has sample questions marked as a *strength* or a *weakness* of that pattern,
plus settings ("knobs") such as hops, top-k, few-shot on/off, self-correction on/off or graph
density, so you can reproduce the trade-offs the article describes.

## The data

One domain, three public sources, each feeding the part of the graph it is best at:

| Source | What it contributes | Licence |
|---|---|---|
| [Wikidata](https://www.wikidata.org) (SPARQL) | Turing Award laureates and their structured facts: awards with years, employers, education, doctoral advisors and students, citizenship, fields | CC0 |
| [Wikipedia](https://en.wikipedia.org) (MediaWiki API) | Biographies and about 40 concept and institution pages; text chunks for vector search and the input for LLM extraction | CC BY-SA 4.0 |
| [arXiv](https://arxiv.org) (export API) | Paper abstracts by selected laureates: a sparse metadata graph (`AUTHORED`, `HAS_TOPIC`) | metadata CC0 |

Claude (the fast model) extracts entities and relationships from the Wikipedia text against a
fixed ontology (structured outputs), so the graph has both precise metadata edges and fuzzier
LLM-extracted edges. Every node and edge keeps its `origin` and its `source_document_ids` (lineage),
which the Graph-First pattern relies on.

Extracted names are resolved against the existing graph (exact name, known aliases, then a unique
first-and-last-name match for people, so "Herbert A. Simon" joins "Herbert Simon"). Relationships that
break the ontology (wrong direction or labels) are rejected, and extracted entities that end up with no
relationship at all are dropped. The committed snapshot has about 4,900 nodes and 8,000 relationships,
of which about 2,600 are LLM-extracted; a full extraction run costs well under a dollar with Claude Haiku.

Ontology: `Person`, `Organization`, `Award`, `Concept`, `Country`, `Paper`, with relationships
`WON`, `WORKED_AT`, `EDUCATED_AT`, `STUDENT_OF`, `CITIZEN_OF`, `WORKS_ON`, `DEVELOPED`,
`COLLABORATED_WITH`, `FOUNDED`, `INFLUENCED`, `PART_OF`, `LOCATED_IN`, `AUTHORED`, `HAS_TOPIC`.

A prebuilt snapshot of the graph is committed under `data/snapshot/`, so you can load it without
scraping or paying for extraction. Embeddings are recomputed locally on load.

## Architecture

```
frontend/ (React + Vite + TypeScript)      graphrag_demo/ (Python)
  pattern menu, explainer, pipeline   SSE    api.py        FastAPI, streams trace events
  diagram, chat, trace, graph view  <----->  patterns/     one module per pattern
                                             retrieval.py  vector search, entity resolution, ego graphs
                                             llm.py        Claude API (streaming, structured outputs, tools)
                                             db.py         Neo4j access, schema injection, read-only guard
                                             ingest/       scrapers, LLM extraction, snapshot, loader
                    Neo4j 5 (Docker): graph + native vector indexes
                    fastembed (BAAI/bge-small-en-v1.5): local embeddings, no extra API
```

- **LLM:** the official `anthropic` Python SDK. The main model writes Cypher, synthesizes
  answers and runs the agent; the fast model does routing, extraction and formatting.
  Both are set in `config.yaml`.
- **Safety for generated Cypher:** LLM-written queries run in read transactions with a timeout,
  behind a guard that rejects write clauses.
- **Telemetry:** every step reports duration, LLM calls and tokens, which the overview page
  aggregates per pattern ("Measured in this session").

## Running it

Requirements: Python 3.11+, Node.js 20+, Docker, a Claude API key.

```bash
git clone https://github.com/yrapoport/graphrag.git && cd graphrag
python -m venv .venv && source .venv/bin/activate
make install          # pip install -r requirements.txt, npm install
make config           # creates config.yaml from config.example.yaml
```

Put your API key in `config.yaml` (`anthropic.api_key`). The file is git-ignored. Then:

```bash
make up               # Neo4j on bolt://localhost:7687, browser UI on http://localhost:7474
make load             # load the prebuilt snapshot (a few minutes: embeds about 5,000 nodes and chunks)
make frontend         # build the React app into graphrag_demo/static
make run              # http://127.0.0.1:8000
```

To rebuild the graph from the sources instead of the snapshot:

```bash
make ingest           # scrape (cached under data/raw), LLM extraction, snapshot, load
make ingest-sparse    # same without LLM extraction: metadata graph only, no API key needed
```

Scraping takes a while the first time (Wikidata, about 120 Wikipedia pages, arXiv with polite
delays); everything is cached, so later runs are fast. Pass `--refresh` to
`python -m graphrag_demo.ingest` to scrape again.

For frontend development run `make run` and `make dev` side by side; Vite proxies `/api` to the
Python server.

### Configuration

All settings live in `config.yaml` (see `config.example.yaml` for every option). Any value can be
overridden with an environment variable named `GRAPHRAG_<SECTION>__<KEY>`, for example
`GRAPHRAG_ANTHROPIC__API_KEY` or `GRAPHRAG_NEO4J__PASSWORD`. A different config path can be set
with `GRAPHRAG_CONFIG`.

### Tests

```bash
make test
```

The unit tests are offline: no Neo4j, network or API key needed.

## Notes and limitations

- This is a teaching tool, not a production system: one process, in-memory chat history,
  no authentication. Bind it to localhost (the default).
- LLM extraction is imperfect: the dashed purple edges in the graph view
  are LLM-extracted and can be wrong. Toggle "Graph density" in the Graph-First pattern to
  compare with the metadata-only graph.
- Answers cite their sources (`[n]` for text chunks, `(graph)` for graph facts), so you can check
  them against the trace.
