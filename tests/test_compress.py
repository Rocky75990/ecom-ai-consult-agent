# -*- coding: utf-8 -*-
"""上下文压缩单测（compress.py）：token 估算 / 预算内直通 / 无 LLM 降级 / 分层压缩。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from compress import estimate_tokens, compress_history, compress_history_layered  # noqa: E402

HIST = [
    {"role": "user", "content": "我预算 200 以内"},
    {"role": "assistant", "content": "好的，为您推荐 200 元以内的商品。"},
    {"role": "user", "content": "耳机续航多久"},
]


def test_estimate_tokens():
    assert estimate_tokens("") == 0.0
    assert abs(estimate_tokens("123") - 2.0) < 1e-9  # 3 字符 / 1.5


def test_within_budget_returns_as_is():
    out = compress_history(HIST, max_tokens=10000)
    assert out == HIST


def test_over_budget_without_llm_keeps_recent():
    out = compress_history(HIST, max_tokens=1, url=None, api_key=None, keep_last=2)
    assert len(out) == 2
    assert out[-1]["content"] == "耳机续航多久"


def test_over_budget_with_llm_summarizes():
    calls = []

    def fake(url, api_key, model, prompt):
        calls.append(prompt)
        return "用户预算 200 以内，咨询耳机。"

    import compress as cmod
    orig = cmod.llm_chat
    cmod.llm_chat = fake
    try:
        out = compress_history(HIST, max_tokens=1, url="http://x", api_key="k",
                               model="m", keep_last=1)
    finally:
        cmod.llm_chat = orig
    assert len(calls) == 1
    assert out[0]["role"] == "system"
    assert "早前对话摘要" in out[0]["content"]
    assert out[-1]["content"] == "耳机续航多久"


def test_layered_no_llm_fallback_recent():
    out = compress_history_layered(HIST, max_tokens=1, url=None, api_key=None)
    assert len(out) <= 3
    assert out[-1]["content"] == "耳机续航多久"


def test_layered_l2_then_l3():
    calls = []

    def fake(url, api_key, model, prompt):
        calls.append(prompt)
        return "很长很长的摘要" * 100  # 摘要本身超预算 → 触发 L3 再摘要

    import compress as cmod
    orig = cmod.llm_chat
    cmod.llm_chat = fake
    try:
        out = compress_history_layered(HIST, max_tokens=1, url="http://x", api_key="k",
                                       model="m", keep_last=1)
    finally:
        cmod.llm_chat = orig
    # L2 摘要后仍超预算 → L3 再摘要 → 仍超 → 兜底只留最近轮
    assert len(calls) == 2
    assert out == HIST[-1:]
