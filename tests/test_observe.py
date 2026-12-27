# -*- coding: utf-8 -*-
"""观测门面单测（observe.py）：Noop 默认、langfuse 缺依赖/缺 key 降级、span 不抛。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observe import NoopTracer, build_tracer  # noqa: E402


def test_default_is_noop():
    t = build_tracer({})
    assert isinstance(t, NoopTracer)


def test_langfuse_missing_key_falls_back():
    t = build_tracer({"observability": {"provider": "langfuse", "public_key": "", "secret_key": ""}})
    assert isinstance(t, NoopTracer)


def test_langfuse_missing_package_falls_back():
    # 本机无 langfuse 包 → 即使有 key 也降级 none
    t = build_tracer({"observability": {"provider": "langfuse",
                                        "public_key": "pk", "secret_key": "sk"}})
    assert isinstance(t, NoopTracer)


def test_noop_span_contextmanager():
    t = NoopTracer()
    events = []
    with t.span("answer", intent="spec"):
        events.append("in")
    assert events == ["in"]


def test_noop_span_swallows_inner_exception_properly():
    # span 本身不拦截异常（观测失败不影响主流程，但业务异常应照常传播）
    t = NoopTracer()
    try:
        with t.span("x"):
            raise ValueError("业务错误")
    except ValueError:
        pass
    else:
        raise AssertionError("业务异常应该照常传播")
