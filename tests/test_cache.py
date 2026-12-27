# -*- coding: utf-8 -*-
"""缓存层单测（cache.py）：MemoryCache / LayeredCache（L1 LRU + L2 回填）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cache import MemoryCache, LayeredCache  # noqa: E402


def test_memory_cache_answer_roundtrip():
    c = MemoryCache()
    assert c.get_answer("q") is None
    c.set_answer("q", "a1")
    assert c.get_answer("q") == "a1"


def test_memory_cache_session_messages():
    c = MemoryCache()
    c.push_message("s1", "user", "你好")
    c.push_message("s1", "assistant", "您好")
    msgs = c.get_messages("s1")
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert c.get_messages("不存在") == []


def test_layered_l1_hit_returns_without_l2():
    hits = []

    class SpyL2:
        name = "spy"

        def get_answer(self, q):
            hits.append(q)
            return "from-l2"

        def set_answer(self, q, a, ttl=300):
            pass

        def push_message(self, *a):
            pass

        def get_messages(self, *a):
            return []

        def clear(self):
            pass

    l2 = SpyL2()
    cache = LayeredCache(l2)
    cache.set_answer("q", "v1")   # 同时写 L1 + L2
    assert cache.get_answer("q") == "v1"
    assert hits == []             # L1 命中，没碰 L2


def test_layered_l2_miss_backfills_l1():
    class SpyL2:
        name = "spy"

        def __init__(self):
            self.data = {"q": "from-l2"}

        def get_answer(self, q):
            return self.data.get(q)

        def set_answer(self, q, a, ttl=300):
            self.data[q] = a

        def push_message(self, *a):
            pass

        def get_messages(self, *a):
            return []

        def clear(self):
            pass

    l2 = SpyL2()
    cache = LayeredCache(l2)
    assert cache.get_answer("q") == "from-l2"   # L1 未命中 → L2 命中
    l2.data["q"] = "changed"
    assert cache.get_answer("q") == "from-l2"   # 已回填 L1，不再看 L2


def test_layered_lru_eviction():
    cache = LayeredCache(MemoryCache(), l1_size=2)
    cache.set_answer("a", "1")
    cache.set_answer("b", "2")
    cache.set_answer("c", "3")   # 挤出 a
    assert cache._l1_get("a") is None
    assert cache._l1_get("b") == "2"
    assert cache._l1_get("c") == "3"


def test_layered_lru_touch_moves_to_end():
    cache = LayeredCache(MemoryCache(), l1_size=2)
    cache.set_answer("a", "1")
    cache.set_answer("b", "2")
    cache.get_answer("a")        # 触摸 a → a 变最新
    cache.set_answer("c", "3")   # 挤出 b
    assert cache._l1_get("b") is None
    assert cache._l1_get("a") == "1"
