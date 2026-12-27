"""Tests for :func:`nova.brain.build_brain`."""

from __future__ import annotations

from nova.brain import build_brain
from nova.brain.search import WebSearchClient
from nova.config import LlmConfig


def test_build_brain_closes_search_client(monkeypatch):
    closed: list[bool] = []
    monkeypatch.setattr(WebSearchClient, "close", lambda self: closed.append(True))

    brain = build_brain(LlmConfig(api_key="key", model="model"))
    brain.close()

    assert closed == [True]
