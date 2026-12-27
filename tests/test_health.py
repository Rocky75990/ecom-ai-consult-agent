# -*- coding: utf-8 -*-
"""健康检查单测（health.py）：就绪判定（kb/缓存/LLM）+ /ready 接口冒烟。"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from health import readiness  # noqa: E402


class _KB:
    def __init__(self, boom=False):
        self.boom = boom

    def kb_status(self):
        if self.boom:
            raise RuntimeError("db locked")
        return {"total": 47, "versions": [{"version": "v1", "n": 47, "latest": "2026-01-01"}], "sources": []}


class _Cache:
    name = "memory"

    def __init__(self, boom=False):
        self.boom = boom

    def get_answer(self, q):
        if self.boom:
            raise ConnectionError("redis down")
        return None


class _Retriever:
    def __init__(self, kb):
        self.bm25 = kb


class _LLM:
    model = "deepseek-chat"


class _Agent:
    def __init__(self, kb=None, cache=None):
        self.retriever = _Retriever(kb or _KB())
        self.cache = cache or _Cache()
        self.llm = _LLM()


def test_ready_all_ok():
    r = readiness(_Agent())
    assert r["ready"] is True and r["status"] == "ready"
    assert r["checks"]["kb"]["ok"] is True
    assert r["checks"]["cache"]["backend"] == "memory"
    assert r["checks"]["llm"]["configured"] is True


def test_not_ready_when_kb_fails():
    r = readiness(_Agent(kb=_KB(boom=True)))
    assert r["ready"] is False
    assert r["checks"]["kb"]["ok"] is False


def test_not_ready_when_cache_fails():
    r = readiness(_Agent(cache=_Cache(boom=True)))
    assert r["ready"] is False
    assert r["checks"]["cache"]["ok"] is False


def test_mock_llm_reported_as_unconfigured():
    class _MockLLM:
        model = "mock"

    a = _Agent()
    a.llm = _MockLLM()
    r = readiness(a)
    assert r["checks"]["llm"]["configured"] is False
    assert r["ready"] is True  # LLM 未配置不算未就绪（MockLLM 离线可用）


def test_ready_endpoint_smoke():
    """TestClient 冒烟：/health 200、/ready 200（embedding 关闭避免加载模型）。"""
    os.environ.setdefault("EMBEDDING_PROVIDER", "none")
    os.environ.setdefault("RERANK_PROVIDER", "none")
    from fastapi.testclient import TestClient
    import app as app_module
    client = TestClient(app_module.app)
    health = client.get("/health")
    assert health.status_code == 200
    ready = client.get("/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["checks"]["kb"]["ok"] is True
