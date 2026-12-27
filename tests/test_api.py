# -*- coding: utf-8 -*-
"""前端配套 API 单测：/chat meta、/kb/search、/cases、/sessions、SPA 路由。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("EMBEDDING_PROVIDER", "none")
os.environ.setdefault("RERANK_PROVIDER", "none")


def _client():
    from fastapi.testclient import TestClient
    import app as app_module
    return TestClient(app_module.app)


def test_chat_returns_meta():
    c = _client()
    r = c.post("/chat", json={"question": "耳机多少钱"})
    assert r.status_code == 200
    body = r.json()
    assert "199 元" in body["answer"]
    meta = body["meta"]
    assert meta["intent"] == "price"
    assert meta["skill"] == "price"
    assert meta["latency_ms"] >= 0


def test_chat_cached_response_keeps_meta():
    """命中原答案缓存时也要返回 intent/product，且评测用的证据不丢。"""
    c = _client()
    q = "HiTune T5 的降噪深度是多少？"
    first = c.post("/chat", json={"question": q}).json()
    second = c.post("/chat", json={"question": q}).json()
    assert "42dB" in first["answer"] and "42dB" in second["answer"]
    assert first["meta"]["intent"] == "spec"
    assert second["meta"]["intent"] == "spec"
    assert "HiTune T5" in (second["meta"].get("product") or "")


def test_kb_search():
    c = _client()
    r = c.get("/kb/search", params={"q": "续航", "top_k": 5})
    assert r.status_code == 200
    docs = r.json()["docs"]
    assert len(docs) >= 1
    assert all("doc_id" in d and "content" in d for d in docs)


def test_cases_list():
    c = _client()
    r = c.get("/cases")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] > 0
    assert "question" in body["cases"][0]


def test_sessions_messages():
    c = _client()
    r = c.get("/sessions/unknown-session/messages")
    assert r.status_code == 200
    assert r.json()["messages"] == []


def test_spa_index_and_history_route():
    import app as app_module
    if not app_module.FRONTEND_DIST.exists():
        return  # 未构建前端时跳过（CI 在测试前会 npm run build）
    c = _client()
    for path in ("/", "/dashboard", "/knowledge", "/annotate"):
        r = c.get(path)
        assert r.status_code == 200, path
        assert 'id="root"' in r.text
