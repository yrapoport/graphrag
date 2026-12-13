"""Local text embeddings (fastembed, ONNX runtime, CPU only).

Used for two things, exactly as in the article:

* the vector store of document chunks (classic vector RAG), and
* "Semantic Graph Search": embeddings of graph nodes, so a query can find its
  entry node even when the wording does not match the node name exactly.
"""

from __future__ import annotations

import asyncio
from functools import lru_cache
from pathlib import Path

from .config import ROOT, get_settings

DIMENSIONS = 384  # bge-small-en-v1.5 / all-MiniLM-L6-v2


@lru_cache(maxsize=1)
def _model():
    from fastembed import TextEmbedding

    settings = get_settings().embeddings
    cache_dir = Path(settings.cache_dir)
    if not cache_dir.is_absolute():
        cache_dir = ROOT / cache_dir
    return TextEmbedding(settings.model, cache_dir=str(cache_dir))


def embed_texts(texts: list[str], batch_size: int = 64) -> list[list[float]]:
    if not texts:
        return []
    return [vector.tolist() for vector in _model().embed(texts, batch_size=batch_size)]


def embed_query_sync(text: str) -> list[float]:
    # bge models recommend an instruction prefix for short retrieval queries.
    return next(iter(_model().query_embed([text]))).tolist()


async def embed_query(text: str) -> list[float]:
    return await asyncio.to_thread(embed_query_sync, text)


def warm_up() -> None:
    embed_texts(["warm up"])
