"""Configuration loading.

Settings live in ``config.yaml`` at the repository root (git-ignored). The file
``config.example.yaml`` documents every option. Environment variables of the
form ``GRAPHRAG_<SECTION>__<KEY>`` override single values, which is handy for
containers and CI (for example ``GRAPHRAG_NEO4J__URI=bolt://neo4j:7687``).
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


class AnthropicSettings(BaseModel):
    api_key: str = ""
    main_model: str = "claude-opus-5-5"
    fast_model: str = "claude-haiku-5-5"
    main_effort: str = "medium"
    fast_effort: str = "low"
    refusal_fallbacks: bool = True


class Neo4jSettings(BaseModel):
    uri: str = "bolt://localhost:7687"
    user: str = "neo4j"
    password: str = "graphrag-demo"


class EmbeddingSettings(BaseModel):
    model: str = "BAAI/bge-small-en-v1.5"
    cache_dir: str = ".cache/fastembed"


class IngestSettings(BaseModel):
    user_agent: str = "graphrag-patterns-demo/1.0 (educational demo)"
    wikipedia_max_chars: int = 30000
    arxiv_max_per_author: int = 40
    extraction_concurrency: int = 6


class ServerSettings(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class Settings(BaseModel):
    anthropic: AnthropicSettings = Field(default_factory=AnthropicSettings)
    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    embeddings: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    ingest: IngestSettings = Field(default_factory=IngestSettings)
    server: ServerSettings = Field(default_factory=ServerSettings)

    @property
    def api_key_configured(self) -> bool:
        key = self.anthropic.api_key.strip()
        return bool(key) and key != "sk-ant-..."


def _apply_env_overrides(data: dict) -> dict:
    prefix = "GRAPHRAG_"
    for name, value in os.environ.items():
        if not name.startswith(prefix) or "__" not in name:
            continue
        section, key = name[len(prefix):].lower().split("__", 1)
        data.setdefault(section, {})[key] = value
    return data


def load_settings(path: Path | None = None) -> Settings:
    path = path or Path(os.environ.get("GRAPHRAG_CONFIG", DEFAULT_CONFIG_PATH))
    data: dict = {}
    if path.exists():
        data = yaml.safe_load(path.read_text()) or {}
    return Settings.model_validate(_apply_env_overrides(data))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()
