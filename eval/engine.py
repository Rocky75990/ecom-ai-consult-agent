# -*- coding: utf-8 -*-
"""评测引擎：检索 / 路由 / 回答三对象评测 + 双判官 + 结果存档 + 回归对比。

对外：
- run_full()     跑一轮完整评测，返回结果 dict，并可落盘 eval/results/runs/{run_id}.json；
- list_runs()    列出历史评测（只读 summary，不加载全部明细）；
- load_run()     加载某一轮完整结果；
- compare_runs() 两轮对比：指标 delta + 修复/退化/badcase 流转 + 判官一致性。

结果文件结构：
{
  "run_id", "created_at", "summary": {...头条指标...},
  "retrieval": {...}, "intent": {...}, "answer": {...},
  "judge_consistency": {...},
  "badcases": [...], "per_case": [...]
}
"""
import json
import time
from pathlib import Path

try:  # 兼容两种导入方式：`python eval/run.py`（脚本）与 `import eval.engine`（服务/测试）
    from eval.retriever_eval import evaluate as _evaluate_retrieval
    from eval.judge import Judge
    from eval.llm_judge import LLMJudge
except ImportError:  # pragma: no cover
    from retriever_eval import evaluate as _evaluate_retrieval
    from judge import Judge
    from llm_judge import LLMJudge

HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
RUNS_DIR = RESULTS_DIR / "runs"
LATEST_PATH = RESULTS_DIR / "latest.json"


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _run_id():
    return time.strftime("%Y%m%d-%H%M%S")


# ---------------------------------------------------------------- 三对象评测

def evaluate_retrieval(retriever, cases, top_k=5, catalog=None):
    """检索对象：recall@k / precision@k / MRR（只统计带 gold_docs 的用例）。

    catalog 非空时，检索 query 与生产 Agent 一样做历史指代/短型号补全；
    检索召回与回答生成因此评估的是同一条检索路径。
    """
    rows = _evaluate_retrieval(retriever, cases, top_k=top_k, catalog=catalog)
    n = len(rows)
    avg = (lambda key: sum(r[key] for r in rows) / n) if n else (lambda key: 0.0)
    miss = [r for r in rows if r["recall"] < 1.0]
    return {
        "recall_at_k": round(avg("recall"), 4),
        "precision_at_k": round(avg("precision"), 4),
        "mrr": round(avg("rr"), 4),
        "n_annotated": n,
        "miss": [{"id": r["id"], "question": r["question"],
                  "gold": r["gold"], "retrieved": r["retrieved"]} for r in miss],
    }


def evaluate_intent(router, cases):
    """路由对象：意图分类准确率。"""
    ok = 0
    errors = []
    for c in cases:
        pred = router.route(c["question"], c.get("history"))
        if pred == c["intent"]:
            ok += 1
        else:
            errors.append({"id": c["id"], "question": c["question"],
                           "expected": c["intent"], "got": pred})
    n = len(cases)
    return {"accuracy": round(ok / n, 4) if n else 0.0, "passed": ok, "total": n, "errors": errors}


def evaluate_answers(answer_fn, cases, keyword_judge=None, llm_judge=None):
    """回答对象：关键词判官 + LLM 判官（双轨对照），输出逐用例明细 + 汇总 + badcases。

    answer_fn(question, history) -> 字符串答案，或 {"answer": str, "evidence": str}。
    dict 返回时 evidence 会喂给 LLM 判官（判「引用是否真实存在」的依据）。
    """
    kw_judge = keyword_judge or Judge()
    rows = []
    kw_ok = llm_ok = llm_total = 0
    badcases = []
    llm_error = None

    for c in cases:
        res = answer_fn(c["question"], c.get("history"))
        if isinstance(res, dict):
            ans, evidence = res.get("answer", ""), res.get("evidence", "")
        else:
            ans, evidence = res, ""
        kw = kw_judge.check(c, ans)
        llm = llm_judge.judge(c, c["question"], ans, evidence) if llm_judge is not None else None
        llm_avail = bool(llm and llm.get("ok"))
        if llm is not None and not llm_avail and llm_error is None:
            llm_error = llm.get("error")
        if kw["passed"]:
            kw_ok += 1
        if llm_avail:
            llm_total += 1
            if llm["passed"]:
                llm_ok += 1

        case_pass = kw["passed"] and (not llm_avail or llm["passed"])
        row = {
            "id": c["id"], "intent": c.get("intent"), "question": c["question"],
            "answer_preview": ans[:120],
            "keyword": {"passed": kw["passed"],
                        "missing": kw["missing_keywords"], "forbidden": kw["hit_forbidden"],
                        "citation_ok": kw["citation_ok"]},
            "llm": ({"passed": llm["passed"], "scores": llm["scores"], "reason": llm["reason"]}
                    if llm_avail else None),
            "passed": case_pass,
        }
        rows.append(row)

        if not case_pass:
            fail_reasons = []
            if not kw["passed"]:
                if kw["missing_keywords"]:
                    fail_reasons.append(f"缺关键词 {kw['missing_keywords']}")
                if kw["hit_forbidden"]:
                    fail_reasons.append(f"命中禁止词 {kw['hit_forbidden']}")
                if not kw["citation_ok"]:
                    fail_reasons.append("缺引用 [来源]")
            if llm_avail and not llm["passed"]:
                fail_reasons.append(f"LLM判官不通过：{llm['reason'] or '—'}")
            badcases.append({
                "id": c["id"], "intent": c.get("intent"), "question": c["question"],
                "answer_preview": ans[:200],
                "fail_reasons": fail_reasons,
                "keyword": row["keyword"], "llm": row["llm"],
            })

    n = len(cases)
    answer = {
        "keyword": {"passed": kw_ok, "total": n, "rate": round(kw_ok / n, 4) if n else 0.0},
        "llm": {"passed": llm_ok, "total": llm_total,
                "rate": round(llm_ok / llm_total, 4) if llm_total else None,
                "unavailable": not llm_total, "error": llm_error},
        "overall": {"passed": sum(1 for r in rows if r["passed"]), "total": n,
                    "rate": round(sum(1 for r in rows if r["passed"]) / n, 4) if n else 0.0},
    }
    return {"rows": rows, "badcases": badcases, "aggregate": answer}


def judge_consistency(rows):
    """双判官一致性：两判官都可用时，通过/不通过是否一致。"""
    agree = kw_pass_llm_fail = kw_fail_llm_pass = 0
    for r in rows:
        llm = r.get("llm")
        if not llm:
            continue
        kw_p = r["keyword"]["passed"]
        if kw_p == llm["passed"]:
            agree += 1
        elif kw_p and not llm["passed"]:
            kw_pass_llm_fail += 1
        else:
            kw_fail_llm_pass += 1
    n = agree + kw_pass_llm_fail + kw_fail_llm_pass
    return {
        "n_compared": n,
        "agreement": round(agree / n, 4) if n else None,
        "kw_pass_llm_fail": kw_pass_llm_fail,
        "kw_fail_llm_pass": kw_fail_llm_pass,
    }


# ---------------------------------------------------------------- 汇总执行

def build_harness(config, force_mock=False):
    """构建 Harness（多 Agent 调度，answer_fn 的默认实现）。"""
    from agent import ConsultAgent
    from recommend import RecommendAgent
    from harness import Harness

    agent = ConsultAgent(config, force_mock=force_mock)
    return Harness(
        {"consult": agent, "recommend": RecommendAgent(config)},
        agent.router, agent.store,
    )


def run_full(config, cases=None, judge_mode="both", mock=False, save=True,
             results_dir=None, answer_fn=None):
    """一轮完整评测。judge_mode: both | keyword | llm。返回结果 dict。"""
    from hybrid import HybridRetriever  # 延迟导入，避免无 faiss 环境加载失败

    cases = list(cases) if cases is not None else json.loads(
        (HERE / "cases.json").read_text(encoding="utf-8"))

    # 组装被测对象
    harness = build_harness(config, force_mock=mock)
    agent = harness.agents["consult"]

    def _catalog_evidence(cfg):
        """推荐类问题的「证据」= 商品目录（推荐不依赖检索，判官核对目录即可）。"""
        lines = []
        for p in cfg.get("catalog", []):
            tags = "、".join(p.get("tags", []))
            lines.append(f"- [来源: 商品目录] {p['name']}（品类 {p.get('category', '')}，"
                         f"参考价 {p.get('price')} 元）特点：{tags}")
        return "\n".join(lines)

    def _answer_with_evidence(question, history):
        """与 Harness 相同的意图分派，但额外带回证据（给判官）。"""
        intent = agent.router.route(question, history)
        if intent == "recommend":
            ans = harness.agents["recommend"].run(question, history, {})
            return {"answer": ans, "evidence": _catalog_evidence(config)}
        collect = {}
        ans = agent.answer(question, history, _collect=collect)
        docs = collect.get("docs") or []
        evidence = "\n".join(f"- [来源: {d['doc_id']}] {d['content']}" for d in docs)
        return {"answer": ans, "evidence": evidence}

    fn = answer_fn or _answer_with_evidence

    # 判官
    kw_judge = Judge()
    llm_judge = None
    if judge_mode in ("both", "llm"):
        llm_judge = LLMJudge.from_config(config)

    t0 = time.time()
    retrieval = evaluate_retrieval(agent.retriever, cases, top_k=agent.top_k,
                                   catalog=config.get("catalog"))
    intent = evaluate_intent(agent.router, cases)
    ans = evaluate_answers(fn, cases, kw_judge, llm_judge)
    consistency = judge_consistency(ans["rows"])

    # 知识库血缘：记录这轮评测对应哪个 KB 状态（评测 ⇄ 数据中台联动）
    try:
        kb = agent.retriever.bm25.kb_status()
        kb_info = {"total": kb["total"],
                   "versions": [v["version"] for v in kb["versions"]]}
    except Exception:
        kb_info = {"total": None, "versions": []}

    result = {
        "run_id": _run_id(),
        "created_at": _now(),
        "summary": {
            "mode": "mock" if mock else "llm",
            "judge": judge_mode,
            "embedding": agent.embedding.name,
            "reranker": agent.reranker.name,
            "cache": getattr(agent.cache, "name", "?"),
            "retrieval_mode": agent.retriever.mode,
            "n_cases": len(cases),
            "recall_at_k": retrieval["recall_at_k"],
            "mrr": retrieval["mrr"],
            "intent_acc": intent["accuracy"],
            "answer_keyword_rate": ans["aggregate"]["keyword"]["rate"],
            "answer_llm_rate": ans["aggregate"]["llm"]["rate"],
            "answer_overall_rate": ans["aggregate"]["overall"]["rate"],
            "badcase_count": len(ans["badcases"]),
            "kb_total": kb_info["total"],
            "kb_versions": kb_info["versions"],
            "latency_s": round(time.time() - t0, 1),
        },
        "retrieval": retrieval,
        "intent": intent,
        "answer": ans["aggregate"],
        "judge_consistency": consistency,
        "badcases": ans["badcases"],
        "per_case": ans["rows"],
    }

    if save:
        save_run(result, results_dir)
    return result


# ---------------------------------------------------------------- 存档与回归

def save_run(result, results_dir=None):
    d = Path(results_dir) if results_dir else RUNS_DIR
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{result['run_id']}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    if not results_dir:  # 只有默认目录才更新 latest（自定义目录是临时/测试用途）
        LATEST_PATH.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result["run_id"]


def list_runs(results_dir=None):
    d = Path(results_dir) if results_dir else RUNS_DIR
    if not d.exists():
        return []
    out = []
    for p in sorted(d.glob("*.json"), reverse=True):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        out.append({
            "run_id": data.get("run_id", p.stem),
            "created_at": data.get("created_at", ""),
            "summary": data.get("summary", {}),
        })
    return out


def load_run(run_id, results_dir=None):
    d = Path(results_dir) if results_dir else RUNS_DIR
    p = d / f"{run_id}.json"
    if not p.exists():
        raise FileNotFoundError(f"评测结果不存在: {run_id}")
    return json.loads(p.read_text(encoding="utf-8"))


# 参与对比的指标：路径 -> 显示名
_METRICS = [
    ("summary.recall_at_k", "recall@5"),
    ("summary.mrr", "MRR"),
    ("summary.intent_acc", "意图准确率"),
    ("summary.answer_keyword_rate", "回答(关键词判官)"),
    ("summary.answer_llm_rate", "回答(LLM判官)"),
    ("summary.answer_overall_rate", "回答(综合)"),
    ("summary.badcase_count", "badcase 数"),
]


def _get(d, path):
    cur = d
    for part in path.split("."):
        if cur is None:
            return None
        cur = cur.get(part)
    return cur


def compare_runs(a, b):
    """两轮对比：指标 delta + badcase 流转（修复/新增/仍在/退化）。"""
    metrics = []
    for path, label in _METRICS:
        va, vb = _get(a, path), _get(b, path)
        if va is None and vb is None:
            continue
        metrics.append({
            "metric": label,
            "a": va, "b": vb,
            "delta": round(vb - va, 4) if isinstance(va, (int, float)) and isinstance(vb, (int, float)) else None,
        })

    pa = {r["id"]: r for r in a.get("per_case", [])}
    pb = {r["id"]: r for r in b.get("per_case", [])}
    fixed, regressed, still_fail, still_pass = [], [], [], []
    for cid in sorted(set(pa) | set(pb)):
        ia, ib = pa.get(cid), pb.get(cid)
        if ia is None or ib is None:
            continue
        if ia["passed"] != ib["passed"]:
            (regressed if ib["passed"] is False else fixed).append(cid)
        elif ib["passed"]:
            still_pass.append(cid)
        else:
            still_fail.append(cid)

    return {
        "metrics": metrics,
        "fixed": fixed,
        "regressed": regressed,
        "still_fail": still_fail,
        "still_pass_count": len(still_pass),
        "judge_consistency": {
            "a": a.get("judge_consistency"),
            "b": b.get("judge_consistency"),
        },
    }
