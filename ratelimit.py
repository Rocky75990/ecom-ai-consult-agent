# -*- coding: utf-8 -*-
"""滑动窗口限流器（独立成模块，便于单测；app.py 复用）。"""
import threading
import time
from collections import defaultdict


class RateLimiter:
    """滑动窗口限流：每个 key 每分钟最多 rpm 次。

    - key 通常取 API Key 或客户端 IP；
    - 线程安全（lock），O(窗口内请求数) 清理过期时间戳；
    - 与「固定窗口」的区别：滑动窗口按 60s 前的时间戳逐个淘汰，
      不会出现「窗口交界瞬间放行 2 倍流量」的问题（面试常考点）；
    - 过期 key 定期清理：避免 _hits 字典随 key 数量无限增长（内存泄漏修复）。
    """

    def __init__(self, rpm):
        self.rpm = rpm
        self._hits = defaultdict(list)
        self._lock = threading.Lock()
        self._last_sweep = time.time()

    def allow(self, key):
        now = time.time()
        with self._lock:
            if now - self._last_sweep > 60:
                self._sweep(now)
            arr = self._hits[key]
            arr[:] = [t for t in arr if now - t < 60.0]
            if len(arr) >= self.rpm:
                return False
            arr.append(now)
            return True

    def _sweep(self, now):
        """清掉窗口内已无请求的 key（调用方持有锁）。"""
        stale = [k for k, ts in self._hits.items() if not ts or now - ts[-1] >= 60.0]
        for k in stale:
            del self._hits[k]
        self._last_sweep = now

    def sweep(self):
        """手动清理过期 key（测试/运维巡检用）。"""
        with self._lock:
            self._sweep(time.time())

    def remaining(self, key):
        with self._lock:
            now = time.time()
            arr = [t for t in self._hits[key] if now - t < 60.0]
            self._hits[key] = arr
            return max(0, self.rpm - len(arr))
