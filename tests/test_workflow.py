# -*- coding: utf-8 -*-
"""迷你状态机单测（workflow.py）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from workflow import Workflow  # noqa: E402


def test_linear_flow():
    wf = Workflow("demo")
    order = []
    wf.add_node("a", lambda s: (order.append("a"), s)[1])
    wf.add_node("b", lambda s: (order.append("b"), s)[1])
    wf.add_edge("START", "a")
    wf.add_edge("a", "b")
    wf.add_edge("b", "END")
    wf.run({"x": 0})
    assert order == ["a", "b"]


def test_state_flows_between_nodes():
    wf = Workflow("sum")
    wf.add_node("double", lambda s: {"n": s["n"] * 2})
    wf.add_edge("START", "double")
    assert wf.run({"n": 21}) == {"n": 42}


def test_conditional_edges():
    wf = Workflow("cond")
    wf.add_node("route", lambda s: {"branch": "b" if s["n"] > 0 else "c"})
    wf.add_node("b", lambda s: {**s, "result": "positive"})
    wf.add_node("c", lambda s: {**s, "result": "non-positive"})
    wf.add_edge("START", "route")
    wf.add_conditional_edges("route", lambda s: s["branch"])
    wf.add_edge("b", "END")
    wf.add_edge("c", "END")
    assert wf.run({"n": 5})["result"] == "positive"
    assert wf.run({"n": -5})["result"] == "non-positive"


def test_missing_node_raises():
    wf = Workflow("bad")
    wf.add_edge("START", "ghost")
    try:
        wf.run({})
    except RuntimeError as e:
        assert "未定义的节点" in str(e)
    else:
        raise AssertionError("应该抛 RuntimeError")


def test_dead_loop_guard():
    wf = Workflow("loop")
    wf.add_node("a", lambda s: s)
    wf.add_edge("START", "a")
    wf.add_edge("a", "a")  # 自环
    try:
        wf.run({})
    except RuntimeError as e:
        assert "死循环" in str(e)
    else:
        raise AssertionError("应该抛死循环 RuntimeError")
