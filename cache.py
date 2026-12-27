# -*- coding: utf-8 -*-
"""v5 缓存层：Redis 做「答案缓存 + 会话缓存」，可降级到内存版 Redis（fakeredis）。

分层缓存（LayeredCache）：
- L1：进程内 LRU（命中 0 网络开销，最热的问题直接内存返回）；
- L2：Redis（跨进程共享 + TTL，fakeredis 兜底）。
读取顺序 L1 -> L2，L2 命中会回填 L1；写入同时写 L1 + L2。

降级策略：真实 Redis 连不上时自动切 fakeredis（内存版，API 与真实 redis 完全一致），
Windows 本机没装 Redis 也能跑；换真实 Redis 只改连接串。
"""
import hashlib
import json
import os
import time
from collections import OrderedDict


def build_cache(config):
    cfg = config.get("cache", {})
    provider = cfg.get("provider", "redis")
    session_ttl = cfg.get("session_ttl", 3600)  # 会话键过期时间（秒），防无限增长

    if provider == "none":
        backend = MemoryCache(session_ttl=session_ttl)
    elif provider == "redis":
        backend = (_try_redis(cfg, session_ttl) or _try_fakeredis(session_ttl)
                   or MemoryCache(session_ttl=session_ttl))
    else:
        backend = MemoryCache(session_ttl=session_ttl)

    if cfg.get("layered", True):
        return LayeredCache(backend, l1_size=cfg.get("l1_size", 256))
    return backend


def _try_redis(cfg, session_ttl=3600):
    try:
        import redis
        url = os.environ.get("CACHE_URL", cfg.get("url", "redis://localhost:6379/0"))
        r = redis.from_url(url, socket_connect_timeout=1)
        r.ping()
        return RedisCache(r, session_ttl=session_ttl)
    except Exception:
        return None


def _try_fakeredis(session_ttl=3600):
    try:
        import fakeredis
        return RedisCache(fakeredis.FakeRedis(), session_ttl=session_ttl)
    except ImportError:
        return None


class LayeredCache:
    """L1 进程内 LRU + L2 Redis（分层缓存）。"""

    def __init__(self, l2, l1_size=256):
        self.l2 = l2
        self.l1_size = l1_size
        self._l1 = OrderedDict()
        self.name = f"layered({l2.name})"

    def _l1_get(self, question):
        if question in self._l1:
            self._l1.move_to_end(question)
            return self._l1[question]
        return None

    def _l1_set(self, question, answer):
        self._l1[question] = answer
        self._l1.move_to_end(question)
        if len(self._l1) > self.l1_size:
            self._l1.popitem(last=False)

    def get_answer(self, question):
        v = self._l1_get(question)
        if v is not None:
            return v
        v = self.l2.get_answer(question)
        if v is not None:
            self._l1_set(question, v)
        return v

    def set_answer(self, question, answer, ttl=300):
        self._l1_set(question, answer)
        self.l2.set_answer(question, answer, ttl)

    def push_message(self, session_id, role, content):
        self.l2.push_message(session_id, role, content)

    def get_messages(self, session_id, limit=10):
        return self.l2.get_messages(session_id, limit)

    def clear(self):
        self._l1.clear()
        self.l2.clear()


class RedisCache:
    """Redis 后端：答案缓存（string + ttl）+ 会话消息（list + ttl 刷新）。"""
    name = "redis"

    def __init__(self, client, session_ttl=3600):
        self.r = client
        self.session_ttl = session_ttl

    @staticmethod
    def _ans_key(question):
        return f"ans:{hashlib.md5(question.encode('utf-8')).hexdigest()}"

    def get_answer(self, question):
        v = self.r.get(self._ans_key(question))
        return v.decode("utf-8") if isinstance(v, bytes) else v

    def set_answer(self, question, answer, ttl=300):
        self.r.setex(self._ans_key(question), ttl, answer)

    def push_message(self, session_id, role, content):
        self.r.rpush(f"msg:{session_id}", json.dumps({"role": role, "content": content}, ensure_ascii=False))
        # 会话键续期：活跃会话滑动 TTL，不活跃会话自动过期，list 不会无限增长
        self.r.expire(f"msg:{session_id}", self.session_ttl)

    def get_messages(self, session_id, limit=10):
        items = self.r.lrange(f"msg:{session_id}", -limit, -1)
        return [json.loads(x) for x in items]

    def clear(self):
        self.r.flushdb()


class MemoryCache:
    """纯内存兜底（无 Redis 依赖时的最小实现，带会话 TTL）。"""
    name = "memory"

    def __init__(self, session_ttl=3600):
        self._ans = {}
        self._msg = {}
        self._msg_ts = {}
        self.session_ttl = session_ttl

    def get_answer(self, question):
        return self._ans.get(question)

    def set_answer(self, question, answer, ttl=300):
        self._ans[question] = answer

    def push_message(self, session_id, role, content):
        self._msg.setdefault(session_id, []).append({"role": role, "content": content})
        self._msg_ts[session_id] = time.time()

    def get_messages(self, session_id, limit=10):
        ts = self._msg_ts.get(session_id)
        if ts is not None and time.time() - ts > self.session_ttl:
            self._msg.pop(session_id, None)   # 过期会话清理
            self._msg_ts.pop(session_id, None)
            return []
        return self._msg.get(session_id, [])[-limit:]

    def clear(self):
        self._ans.clear()
        self._msg.clear()
        self._msg_ts.clear()
