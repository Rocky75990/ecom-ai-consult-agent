# -*- coding: utf-8 -*-
"""LLM 判官单测（eval/llm_judge.py）：解析 / 阈值判定 / 降级（mock 传输层，不联网）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.llm_judge import LLMJudge, UnavailableJudge, _extract_json  # noqa: E402


CASE = {"intent": "spec", "required_keywords": ["5.3"], "expect_citation": True}


def test_extract_json_plain():
    assert _extract_json('{"a": 1}') == {"a": 1}


def test_extract_json_fenced():
    assert _extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_embedded_text():
    assert _extract_json('好的，输出如下：{"a": 1} 完毕') == {"a": 1}


def test_extract_json_garbage():
    assert _extract_json("不是 json") == {}


def test_parse_scores_clamped():
    scores, _ = LLMJudge._parse('{"accuracy": 9, "completeness": -2, "relevance": 4.6, "citation": 5, "reason": "ok"}')
    assert scores == {"accuracy": 5, "completeness": 0, "relevance": 5, "citation": 5}


def test_parse_missing_dims_default_zero():
    scores, _ = LLMJudge._parse('{"reason": "只有理由"}')
    assert scores == {"accuracy": 0, "completeness": 0, "relevance": 0, "citation": 0}


def test_pass_rule_full_scores():
    scores = {"accuracy": 5, "completeness": 5, "relevance": 5, "citation": 5}
    assert LLMJudge._pass(scores, CASE) is True


def test_pass_rule_low_accuracy():
    scores = {"accuracy": 3, "completeness": 5, "relevance": 5, "citation": 5}
    assert LLMJudge._pass(scores, CASE) is False


def test_pass_rule_low_relevance():
    scores = {"accuracy": 5, "completeness": 5, "relevance": 2, "citation": 5}
    assert LLMJudge._pass(scores, CASE) is False


def test_pass_rule_missing_keywords_dim():
    scores = {"accuracy": 5, "completeness": 2, "relevance": 5, "citation": 5}
    assert LLMJudge._pass(scores, CASE) is False


def test_pass_rule_no_citation_required():
    case = dict(CASE, expect_citation=False, required_keywords=[])
    scores = {"accuracy": 5, "completeness": 0, "relevance": 5, "citation": 0}
    assert LLMJudge._pass(scores, case) is True


def _fake_judge(content):
    """构造一个传输层被替换的判官。"""
    j = LLMJudge("http://fake", "sk-fake", "fake-model")
    j._call_api = lambda url, key, model, prompt, timeout=60: content
    return j


def test_judge_ok():
    j = _fake_judge('{"accuracy": 5, "completeness": 5, "relevance": 5, "citation": 5, "reason": "全对"}')
    r = j.judge(CASE, "蓝牙版本是多少", "5.3 [来源: manual]", "证据")
    assert r["ok"] is True and r["passed"] is True
    assert r["scores"]["accuracy"] == 5


def test_judge_fail_low_score():
    j = _fake_judge('{"accuracy": 1, "completeness": 1, "relevance": 1, "citation": 1, "reason": "全错"}')
    r = j.judge(CASE, "q", "a", "证据")
    assert r["ok"] is True and r["passed"] is False


def test_judge_transport_error_falls_back():
    j = LLMJudge("http://fake", "sk-fake", "fake-model")

    def boom(url, key, model, prompt, timeout=60):
        raise TimeoutError("超时")

    j._call_api = boom
    r = j.judge(CASE, "q", "a", "证据")
    assert r["ok"] is False and "TimeoutError" in r["error"]


def test_unavailable_judge():
    j = UnavailableJudge("missing key/url")
    assert j.available is False
    r = j.judge(CASE, "q", "a")
    assert r["ok"] is False
