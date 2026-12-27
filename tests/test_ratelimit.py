# -*- coding: utf-8 -*-
"""滑动窗口限流器单测（ratelimit.py）。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ratelimit import RateLimiter  # noqa: E402


def test_allow_within_limit():
    rl = RateLimiter(rpm=3)
    assert rl.allow("k1") and rl.allow("k1") and rl.allow("k1")
    assert rl.allow("k1") is False   # 第 4 次被限


def test_keys_isolated():
    rl = RateLimiter(rpm=1)
    assert rl.allow("k1") is True
    assert rl.allow("k2") is True    # 别的 key 不受影响
    assert rl.allow("k1") is False


def test_window_slides_after_60s():
    rl = RateLimiter(rpm=2)
    assert rl.allow("k1") and rl.allow("k1")
    assert rl.allow("k1") is False
    rl._hits["k1"] = [t - 61 for t in rl._hits["k1"]]  # 把时间戳拨回 61 秒前（模拟窗口滑走）
    assert rl.allow("k1") is True


def test_remaining():
    rl = RateLimiter(rpm=5)
    assert rl.remaining("k1") == 5
    rl.allow("k1")
    assert rl.remaining("k1") == 4
