# -*- coding: utf-8 -*-
"""记忆/存储层单测（memory.py）：SQLite 会话 checkpoint、画像 upsert、trace。"""
import contextlib
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memory import SessionStore, build_store  # noqa: E402


@contextlib.contextmanager
def tmpdir():
    d = Path(tempfile.mkdtemp())
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_save_and_get_history_order():
    with tmpdir() as d:
        st = SessionStore(d / "s.db")
        try:
            st.save_message("s1", "user", "第一句")
            st.save_message("s1", "assistant", "第一答")
            st.save_message("s1", "user", "第二句")
            hist = st.get_history("s1", limit=2)
            assert [m["role"] for m in hist] == ["assistant", "user"]
            assert hist[-1]["content"] == "第二句"
        finally:
            st.close()


def test_profile_upsert():
    with tmpdir() as d:
        st = SessionStore(d / "s.db")
        try:
            st.set_profile("u1", "预算", "200 元以内")
            st.set_profile("u1", "预算", "300 元以内")  # 覆盖
            st.set_profile("u1", "偏好", "健身")
            assert st.get_profile("u1") == {"预算": "300 元以内", "偏好": "健身"}
            assert st.get_profile("不存在") == {}
        finally:
            st.close()


def test_trace_roundtrip():
    import json as _json
    with tmpdir() as d:
        st = SessionStore(d / "s.db")
        try:
            st.add_trace("s1", "answer", {"intent": "spec", "cost_yuan": 0.001})
            traces = st.traces("s1")
            assert len(traces) == 1
            assert traces[0]["node"] == "answer"
            assert _json.loads(traces[0]["meta"])["intent"] == "spec"
            assert st.traces("别的会话") == []
        finally:
            st.close()


def test_build_store_sqlite_default():
    with tmpdir() as d:
        cfg = {"store": {"provider": "sqlite", "path": str(d / "t.db")}}
        st = build_store(cfg)
        try:
            assert isinstance(st, SessionStore)
        finally:
            st.close()
