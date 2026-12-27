# -*- coding: utf-8 -*-
"""中间件 · LLM 观测门面（observe.py）。

provider:
- none    ：NoopTracer（默认，零开销零行为变化）；
- langfuse：Langfuse（可选依赖；没装/缺 key 自动降级 none 并打警告）。

用途：把「每轮回答的意图/耗时/token/成本」上报到外部观测平台，
trace 表是自研内账，Langfuse 是外部分析台（prompt 版本、成本看板、调用链路）。

用法（agent 内）：
    with self.tracer.span("answer", intent=..., latency_ms=...):
        ...
"""
import os
import time
from contextlib import contextmanager


class NoopTracer:
    name = "none"

    @contextmanager
    def span(self, name, **meta):
        yield

    def log(self, name, **meta):
        pass


class LangfuseTracer:
    name = "langfuse"

    def __init__(self, public_key, secret_key, host=None):
        try:
            from langfuse import Langfuse
        except ImportError:
            raise RuntimeError("langfuse provider 需要 langfuse 包（pip install langfuse）")
        kwargs = {"public_key": public_key, "secret_key": secret_key}
        if host:
            kwargs["host"] = host
        self.client = Langfuse(**kwargs)
        self._ok = bool(public_key and secret_key)

    @contextmanager
    def span(self, name, **meta):
        if not self._ok:
            yield
            return
        try:
            with self.client.start_as_current_observation(name=name, input=meta.get("question"),
                                                          metadata=meta):
                yield
        except Exception as e:  # 观测失败绝不影响主流程
            print(f"[observe] langfuse 上报失败：{type(e).__name__}: {e}")
            yield

    def log(self, name, **meta):
        if not self._ok:
            return
        try:
            self.client.trace(name=name, metadata=meta)
        except Exception as e:
            print(f"[observe] langfuse 上报失败：{type(e).__name__}: {e}")


def build_tracer(config):
    """按 config.observability.provider 构建；失败降级 NoopTracer。"""
    cfg = config.get("observability", {})
    provider = os.environ.get("OBSERVABILITY_PROVIDER", cfg.get("provider", "none")).strip()
    if provider == "langfuse":
        key = os.environ.get("LANGFUSE_PUBLIC_KEY", cfg.get("public_key", "")).strip()
        secret = os.environ.get("LANGFUSE_SECRET_KEY", cfg.get("secret_key", "")).strip()
        if key and secret:
            try:
                return LangfuseTracer(key, secret, cfg.get("host"))
            except RuntimeError as e:
                print(f"[observe] 警告：{e}，降级为 none（不观测）")
        else:
            print("[observe] 警告：provider=langfuse 但缺 key，降级为 none")
    return NoopTracer()
