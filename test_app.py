"""Offline tests (no model downloads, no API calls). Run: pytest"""
from fastapi.testclient import TestClient

import api
import query
from ingest import split_markdown

client = TestClient(api.app)


def test_chunks_keep_section():
    chunk = split_markdown("# Tax\n## Residency\n182 days rule", "tax.md")[0]
    assert chunk.metadata == {"source": "tax.md", "section": "Tax > Residency"}
    assert "182 days" in chunk.page_content


def test_no_history_skips_rewrite():
    assert query.condense("What is a tort?", []) == "What is a tort?"


def test_chat(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(query, "answer", lambda q, h: {"answer": "ok", "sources": []})
    assert client.post("/chat", json={"question": "What is bail?"}).json()["answer"] == "ok"
    assert client.post("/chat", json={"question": ""}).status_code == 422


def test_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.post("/chat", json={"question": "What is bail?"}).status_code == 401