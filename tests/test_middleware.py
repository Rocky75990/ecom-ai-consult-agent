# -*- coding: utf-8 -*-
"""中间件集成单测：Agent 的 trace 走消息队列异步落库（mq.enabled 时）。"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent

import contextlib  # noqa: E402
import shutil  # noqa: E402
import tempfile  # noqa: E402
import os  # noqa: E402


@contextlib.contextmanager
def tmpdir():
    d = Path(tempfile.mkdtemp())
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _config(store_path, mq_enabled):
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg["embedding"]["provider"] = "none"
    cfg["rerank"]["provider"] = "none"
    cfg["cache"]["provider"] = "memory"
    cfg["store"]["provider"] = "sqlite"
    cfg["store"]["path"] = store_path
    cfg["mq"] = {"provider": "memory", "enabled": mq_enabled}
    return cfg


def test_trace_async_via_mq():
    from agent import ConsultAgent
    from mq import start_trace_sink
    saved = os.environ.pop("LLM_RERANK_API_KEY", None)
    try:
        with tmpdir() as d:
            agent = ConsultAgent(_config(str(d / "s.db"), mq_enabled=True), force_mock=True)
            try:
                assert agent.mq is not None
                start_trace_sink(agent.mq, agent.store)
                agent.answer("耳机续航多久", session_id="s-mq")
                deadline = time.time() + 5
                while time.time() < deadline and not agent.store.traces("s-mq"):
                    time.sleep(0.05)
                traces = agent.store.traces("s-mq")
                assert len(traces) == 1
                assert traces[0]["node"] == "answer"
                assert "latency_ms" in json.loads(traces[0]["meta"])
            finally:
                agent.mq.stop()
                agent.store.close()
                agent.retriever.bm25.close()
    finally:
        if saved is not None:
            os.environ["LLM_RERANK_API_KEY"] = saved


def test_trace_direct_when_mq_disabled():
    from agent import ConsultAgent
    saved = os.environ.pop("LLM_RERANK_API_KEY", None)
    try:
        with tmpdir() as d:
            agent = ConsultAgent(_config(str(d / "s.db"), mq_enabled=False), force_mock=True)
            try:
                assert agent.mq is None
                agent.answer("耳机续航多久", session_id="s-direct")
                traces = agent.store.traces("s-direct")  # 直写：同步立即可见
                assert len(traces) == 1
            finally:
                agent.store.close()
                agent.retriever.bm25.close()
    finally:
        if saved is not None:
            os.environ["LLM_RERANK_API_KEY"] = saved
