"""Keep the offline tests independent of the developer's environment."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def _no_graphrag_env(monkeypatch):
    """Drop GRAPHRAG_* overrides (an API key in the shell must not leak into config tests)."""
    for name in list(os.environ):
        if name.startswith("GRAPHRAG_"):
            monkeypatch.delenv(name, raising=False)
