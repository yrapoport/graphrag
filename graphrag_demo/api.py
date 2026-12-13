"""FastAPI server: pattern metadata, graph exploration and the streaming chat endpoint.

Run with ``python -m graphrag_demo`` (or ``uvicorn graphrag_demo.api:app``).
The built React app is served from ``graphrag_demo/static`` when present.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db, llm
from .config import get_settings
from .embeddings import warm_up
from .patterns import PATTERNS, clean_settings
from .retrieval import edge_map, node_map
from .trace import Tracer, set_tracer

log = logging.getLogger("graphrag_demo")
STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_: FastAPI):
    await asyncio.to_thread(warm_up)  # load the embedding model once at startup
    yield
    await db.close()


app = FastAPI(title="GraphRAG Patterns Explorer", lifespan=lifespan)


class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    settings: dict[str, Any] | None = None


@app.get("/api/health")
async def health() -> dict[str, Any]:
    settings = get_settings()
    neo4j_ok = await db.ping()
    nodes = 0
    if neo4j_ok:
        try:
            nodes = (await db.read("MATCH (n:Entity) RETURN count(n) AS n"))[0]["n"]
        except Exception:
            neo4j_ok = False
    return {
        "neo4j": neo4j_ok,
        "graph_loaded": nodes > 0,
        "api_key": settings.api_key_configured,
        "main_model": settings.anthropic.main_model,
        "fast_model": settings.anthropic.fast_model,
        "usage": llm.USAGE,  # tokens per model since the server started
    }


@app.get("/api/patterns")
async def patterns() -> list[dict[str, Any]]:
    return [p.info.to_dict() for p in PATTERNS.values()]


@app.get("/api/stats")
async def stats() -> dict[str, Any]:
    try:
        return await db.stats()
    except Exception as exc:
        raise HTTPException(503, f"Neo4j unavailable: {exc}") from exc


@app.get("/api/graph/neighbors")
async def neighbors(id: str, limit: int = 25) -> dict[str, Any]:
    """Expand a node in the graph panel."""
    rows = await db.read(
        f"""
        MATCH (n {{id: $id}})-[r]-(m) WHERE n:Entity OR n:Paper
        WITH n, r, m ORDER BY CASE r.origin WHEN 'wikidata' THEN 0 WHEN 'arxiv' THEN 1 ELSE 2 END
        LIMIT $limit
        RETURN {node_map('n')} AS n, {edge_map('r')} AS r, {node_map('m')} AS m
        """,
        {"id": id, "limit": max(1, min(limit, 100))},
    )
    nodes = {row["n"]["id"]: row["n"] for row in rows} | {row["m"]["id"]: row["m"] for row in rows}
    return {"nodes": list(nodes.values()), "edges": [row["r"] for row in rows]}


def _sse(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, default=str, ensure_ascii=False)}\n\n"


@app.post("/api/chat/{pattern_id}")
async def chat(pattern_id: str, request: ChatRequest) -> StreamingResponse:
    pattern = PATTERNS.get(pattern_id)
    if not pattern:
        raise HTTPException(404, f"Unknown pattern {pattern_id!r}")
    settings = clean_settings(pattern, request.settings)
    queue: asyncio.Queue = asyncio.Queue()
    tracer = Tracer(queue)

    async def worker() -> None:
        set_tracer(tracer)
        try:
            await pattern.run(request.question, settings, tracer)
            await queue.put({"event": "done", "totals": tracer.totals()})
        except llm.LLMError as exc:
            await queue.put({"event": "error", "message": str(exc), "totals": tracer.totals()})
        except db.Neo4jError as exc:
            await queue.put({"event": "error", "message": f"Neo4j error: {exc.message}", "totals": tracer.totals()})
        except Exception as exc:  # report anything else to the UI instead of a silent hang
            log.exception("pattern %s failed", pattern_id)
            await queue.put({"event": "error", "message": f"{type(exc).__name__}: {exc}", "totals": tracer.totals()})

    async def stream() -> AsyncIterator[str]:
        task = asyncio.create_task(worker())
        yield _sse({"event": "start", "pattern": pattern_id, "settings": settings})
        try:
            while True:
                item = await queue.get()
                yield _sse(item)
                if item["event"] in ("done", "error"):
                    break
        finally:
            if not task.done():  # the browser went away: stop spending tokens
                task.cancel()

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
