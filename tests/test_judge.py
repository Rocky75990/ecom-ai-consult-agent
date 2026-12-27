# -*- coding: utf-8 -*-
"""关键词判官单测（eval/judge.py）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.judge import Judge  # noqa: E402


CASE = {
    "required_keywords": ["5.3"],
    "forbidden_keywords": ["5.2"],
    "expect_citation": True,
}


def test_judge_pass_full():
    r = Judge().check(CASE, "蓝牙版本是 5.3，[来源: manual:蓝牙版本]")
    assert r["passed"] is True
    assert r["keyword_ok"] and r["forbidden_ok"] and r["citation_ok"]


def test_judge_fail_missing_keyword():
    r = Judge().check(CASE, "蓝牙版本请查看说明书。[来源: x]")
    assert r["passed"] is False
    assert "5.3" in r["missing_keywords"]


def test_judge_fail_forbidden_keyword():
    r = Judge().check(CASE, "蓝牙版本是 5.2。[来源: x]")
    assert r["passed"] is False
    assert r["hit_forbidden"] == ["5.2"]


def test_judge_fail_missing_citation():
    r = Judge().check(CASE, "蓝牙版本是 5.3。")
    assert r["passed"] is False
    assert r["citation_ok"] is False


def test_judge_no_citation_required():
    case = dict(CASE, expect_citation=False, required_keywords=[], forbidden_keywords=[])
    r = Judge().check(case, "随便答。")
    assert r["passed"] is True
