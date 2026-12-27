# -*- coding: utf-8 -*-
"""P0 修复回归测试：价格按商品 / 缓存键含画像与 KB 版本 / 会话 TTL / 限流清理。"""
import contextlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


@contextlib.contextmanager
def tmpdir():
    d = Path(tempfile.mkdtemp())
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def no_llm_key():
    saved = os.environ.pop("LLM_RERANK_API_KEY", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["LLM_RERANK_API_KEY"] = saved


def _config(store_path=None):
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg["embedding"]["provider"] = "none"
    cfg["rerank"]["provider"] = "none"
    cfg["cache"]["provider"] = "memory"
    cfg["store"]["provider"] = "sqlite"
    if store_path:
        cfg["store"]["path"] = store_path
    return cfg


def _agent(db=None, store_path=None):
    from agent import ConsultAgent
    return ConsultAgent(_config(store_path), db=db, force_mock=True)


# ---------------- 1. 价格按商品 ----------------

def test_price_per_product():
    with tmpdir() as d, no_llm_key():
        agent = _agent(store_path=str(d / "s.db"))
        try:
            bank = agent.answer("充电宝多少钱")      # 充电宝 129
            ear = agent.answer("耳机多少钱")         # 耳机 199
            generic = agent.answer("多少钱")         # 无商品指代 → config 兜底 199
            assert "129 元" in bank, bank
            assert "199 元" in ear, ear
            assert "199 元" in generic, generic
        finally:
            agent.store.close()
            agent.retriever.bm25.close()


# ---------------- 2. 缓存键含用户画像（修复串画像） ----------------

def test_cache_key_includes_profile():
    with tmpdir() as d, no_llm_key():
        agent = _agent(store_path=str(d / "s.db"))
        try:
            agent.store.set_profile("u1", "预算", "100 元以内")
            # u1：画像里有预算 → 回答带「在您的预算 100 元以内」
            a1 = agent.answer("耳机多少钱", user_id="u1")
            assert "在您的预算 100 元以内" in a1, a1
            # 同问题换 u2（无预算画像）→ 不能命中 u1 的缓存
            a2 = agent.answer("耳机多少钱", user_id="u2")
            assert "100 元以内" not in a2, a2
            # u1 再问一次 → 命中缓存，答案一致
            a3 = agent.answer("耳机多少钱", user_id="u1")
            assert a3 == a1
        finally:
            agent.store.close()
            agent.retriever.bm25.close()


def test_cache_key_changes_with_kb_version():
    from db import BM25Retriever
    with tmpdir() as d, no_llm_key():
        bm = BM25Retriever(db_path=d / "k.db", auto_seed=False)
        agent = _agent(db=bm, store_path=str(d / "s.db"))
        try:
            bm.apply_chunks([{"source": "s1", "category": "doc", "title": "续航", "content": "7 小时"}],
                            version="v1")
            k1 = agent._cache_key("耳机续航多久", {})
            bm.apply_chunks([{"source": "s1", "category": "doc", "title": "续航", "content": "8 小时"}],
                            version="v2")
            k2 = agent._cache_key("耳机续航多久", {})
            assert k1 != k2  # KB 版本变了 → 缓存键变化 → 旧缓存自动失效
        finally:
            agent.store.close()


# ---------------- 3. 会话 TTL ----------------

def test_memory_cache_session_ttl():
    from cache import MemoryCache
    c = MemoryCache(session_ttl=0.05)
    c.push_message("s1", "user", "你好")
    assert c.get_messages("s1")
    time.sleep(0.12)
    assert c.get_messages("s1") == []


def test_redis_cache_session_ttl_refresh():
    try:
        import fakeredis
    except ImportError:
        return
    from cache import RedisCache
    r = fakeredis.FakeRedis()
    c = RedisCache(r, session_ttl=30)
    c.push_message("s1", "user", "你好")
    assert r.ttl("msg:s1") > 0  # 会话键有 TTL，不会无限增长


# ---------------- 4. 限流器过期 key 清理 ----------------

def test_ratelimit_sweep_removes_stale_keys():
    from ratelimit import RateLimiter
    rl = RateLimiter(rpm=5)
    rl.allow("k1")
    rl.allow("k2")
    rl._hits["k1"] = [t - 61 for t in rl._hits["k1"]]
    rl._hits["k2"] = [t - 61 for t in rl._hits["k2"]]
    rl.sweep()
    assert "k1" not in rl._hits and "k2" not in rl._hits


def test_ratelimit_auto_sweep_on_allow():
    from ratelimit import RateLimiter
    rl = RateLimiter(rpm=5)
    rl.allow("old")
    rl._hits["old"] = [t - 61 for t in rl._hits["old"]]
    rl._last_sweep = time.time() - 120  # 触发自动清理
    rl.allow("new")
    assert "old" not in rl._hits
