# -*- coding: utf-8 -*-
"""评测引擎单测：检索指标 / 判官一致性 / 结果存档与回归对比（不跑真实模型）。"""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval.engine import evaluate_answers, judge_consistency, compare_runs, save_run, list_runs, load_run  # noqa: E402


class _FakeRetriever:
    def search(self, q, top_k=5):
        return [{"doc_id": "a"}, {"doc_id": "b"}, {"doc_id": "c"}]


CASES = [
    {"id": "c1", "intent": "spec", "question": "q1",
     "gold_docs": ["a"], "required_keywords": ["kw"], "forbidden_keywords": [], "expect_citation": True},
    {"id": "c2", "intent": "spec", "question": "q2",
     "gold_docs": ["x"], "required_keywords": [], "forbidden_keywords": [], "expect_citation": False},
]


def test_evaluate_answers_keyword_only():
    def fn(q, h):
        return "kw 内容 [来源: a]" if q == "q1" else "无引用也行"

    agg = evaluate_answers(fn, CASES)
    assert agg["aggregate"]["keyword"]["passed"] == 2
    assert agg["aggregate"]["overall"]["passed"] == 2
    assert agg["badcases"] == []


def test_evaluate_answers_badcase_collected():
    def fn(q, h):
        return "没有关键词也没有引用"

    agg = evaluate_answers(fn, CASES)
    # c1（有要求）失败；c2 无关键词/引用要求 → 必过
    assert agg["aggregate"]["overall"]["passed"] == 1
    assert len(agg["badcases"]) == 1
    assert agg["badcases"][0]["id"] == "c1"
    reasons = "；".join(agg["badcases"][0]["fail_reasons"])
    assert "缺关键词" in reasons and "缺引用" in reasons


def test_evaluate_answers_llm_judge_unavailable_fallback():
    class NoJudge:
        available = False

        def judge(self, c, q, a, evidence=""):
            return {"ok": False, "error": "missing key"}

    agg = evaluate_answers(lambda q, h: "kw [来源: x]", CASES, llm_judge=NoJudge())
    assert agg["aggregate"]["llm"]["unavailable"] is True
    assert agg["aggregate"]["llm"]["error"] == "missing key"
    # LLM 判官不可用 → 综合只按关键词判官（两题都过）
    assert agg["aggregate"]["overall"]["passed"] == 2


def test_judge_consistency_matrix():
    rows = [
        {"keyword": {"passed": True}, "llm": {"passed": True}},
        {"keyword": {"passed": True}, "llm": {"passed": True}},
        {"keyword": {"passed": True}, "llm": {"passed": False}},
        {"keyword": {"passed": False}, "llm": {"passed": True}},
        {"keyword": {"passed": False}, "llm": None},
    ]
    c = judge_consistency(rows)
    assert c["n_compared"] == 4
    assert abs(c["agreement"] - 0.5) < 1e-9
    assert c["kw_pass_llm_fail"] == 1 and c["kw_fail_llm_pass"] == 1


def test_evaluate_answers_passes_evidence_to_llm_judge():
    """answer_fn 返回 dict 时，evidence 会喂给 LLM 判官（引用真实性判定依据）。"""
    seen = []

    class SpyJudge:
        available = True

        def judge(self, c, q, a, evidence=""):
            seen.append(evidence)
            return {"ok": True, "passed": True, "scores": {"accuracy": 5, "completeness": 5, "relevance": 5, "citation": 5}, "reason": "ok"}

    def fn(q, h):
        return {"answer": "kw [来源: a]", "evidence": "- [来源: a] 5.3"}

    agg = evaluate_answers(fn, CASES, llm_judge=SpyJudge())
    assert agg["aggregate"]["llm"]["total"] == 2
    assert seen == ["- [来源: a] 5.3", "- [来源: a] 5.3"]


def test_evaluate_answers_plain_string_no_evidence():
    def fn(q, h):
        return "kw [来源: a]"

    agg = evaluate_answers(fn, CASES)  # 字符串返回 → evidence 空，兼容旧调用方
    assert agg["aggregate"]["keyword"]["passed"] == 2


def _run(rid, pass_ids):
    per = [{"id": i, "passed": (i in pass_ids), "keyword": {"passed": i in pass_ids}, "llm": None}
           for i in ("c1", "c2", "c3")]
    return {
        "run_id": rid,
        "summary": {"recall_at_k": 0.8, "mrr": 0.7, "intent_acc": 0.9,
                    "answer_keyword_rate": 2 / 3, "answer_llm_rate": None,
                    "answer_overall_rate": 2 / 3, "badcase_count": 1},
        "per_case": per,
    }


def test_compare_runs_transitions():
    a = _run("A", {"c1", "c2"})
    b = _run("B", {"c2", "c3"})
    comp = compare_runs(a, b)
    assert comp["fixed"] == ["c3"]
    assert comp["regressed"] == ["c1"]
    assert comp["still_fail"] == []
    # 指标 delta 存在
    m = {x["metric"]: x for x in comp["metrics"]}
    assert "recall@5" in m


def test_save_and_load_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        result = _run("T1", {"c1"})
        save_run(result, results_dir=d)
        runs = list_runs(results_dir=d)
        assert [r["run_id"] for r in runs] == ["T1"]
        loaded = load_run("T1", results_dir=d)
        assert loaded["summary"]["mrr"] == 0.7
        assert loaded["per_case"][0]["id"] == "c1"


def test_list_runs_skips_corrupt():
    with tempfile.TemporaryDirectory() as d:
        Path(d, "bad.json").write_text("not json", encoding="utf-8")
        save_run(_run("ok", {"c1"}), results_dir=d)
        assert [r["run_id"] for r in list_runs(results_dir=d)] == ["ok"]
