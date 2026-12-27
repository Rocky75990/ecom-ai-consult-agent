# -*- coding: utf-8 -*-
"""评测入口（测评中台 CLI）：python eval/run.py [选项]

三个评测对象分开评（评测对象分离）+ 双判官对照 + 结果存档：
1. 检索器：recall@k / precision@k / MRR
2. 意图路由：准确率
3. 回答质量：关键词判官 + LLM 判官（双轨）

选项：
  --judge {both,keyword,llm}   判官模式（默认 both，无 API Key 时 LLM 判官自动降级）
  --mock                       强制 MockLLM（回答为检索基线）
  --no-save                    不存档结果（默认存档到 eval/results/）
  --ci                         CI 门禁：任一指标低于阈值则以非 0 退出
  --compare A B                对比两轮结果（指标 delta + 修复/退化）
  --cases PATH                 自定义用例文件

CI 阈值（环境变量）：
  EVAL_MIN_INTENT_RATE   意图准确率阈值（默认 100）
  EVAL_MIN_ANSWER_RATE   回答通过率阈值（默认 100）
  EVAL_MIN_RECALL        检索 recall 阈值（默认不设，纯 BM25 基线可不卡）
"""
import argparse
import json
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")  # 统一 UTF-8 输出，避免中文乱码
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from env import load_env  # noqa: E402
load_env()

from engine import run_full, list_runs, load_run, compare_runs  # noqa: E402

INTENT_NAMES = {"spec": "规格", "policy": "政策", "price": "价格",
                "complaint": "投诉", "recommend": "推荐", "unknown": "未识别"}


def print_result(r):
    s = r["summary"]
    print(f"run_id={r['run_id']}  模式={s['mode']}  判官={s['judge']}")
    print(f"向量检索：{s['embedding']} | rerank：{s['reranker']} | cache：{s['cache']}")
    print(f"检索模式：{s['retrieval_mode']}  用例数：{s['n_cases']}  耗时：{s['latency_s']}s")
    print("=" * 40)

    ret = r["retrieval"]
    print(f"检索评测（{ret['n_annotated']} 条带标注用例，top_k=5）：")
    print(f"  recall@5    = {ret['recall_at_k']:.3f}")
    print(f"  precision@5 = {ret['precision_at_k']:.3f}")
    print(f"  MRR         = {ret['mrr']:.3f}")
    for m in ret["miss"]:
        print(f"  - 召回不全 [{m['id']}] {m['question']}")
        print(f"      期望: {m['gold']}  召回: {m['retrieved']}")

    it = r["intent"]
    print("\n" + "=" * 40)
    print(f"意图路由准确率：{it['passed']}/{it['total']} = {it['accuracy'] * 100:.1f}%")
    for e in it["errors"]:
        print(f"  - [{e['id']}] {e['question']} -> 期望 {INTENT_NAMES.get(e['expected'], e['expected'])}，"
              f"实际 {INTENT_NAMES.get(e['got'], e['got'])}")

    a = r["answer"]
    print("\n" + "=" * 40)
    print(f"回答评测：{a['overall']['total']} 条用例")
    print(f"总体通过率（关键词判官{'+LLM判官' if a['llm']['total'] else ''}）："
          f"{a['overall']['passed']}/{a['overall']['total']} = {a['overall']['rate'] * 100:.1f}%")
    print(f"关键词判官：{a['keyword']['passed']}/{a['keyword']['total']} = {a['keyword']['rate'] * 100:.1f}%")
    if a["llm"]["total"]:
        print(f"LLM 判官：{a['llm']['passed']}/{a['llm']['total']} = {a['llm']['rate'] * 100:.1f}%")
    else:
        print(f"LLM 判官：不可用（{a['llm'].get('error') or '未配置 API Key'}），本次为关键词判官单轨")

    c = r["judge_consistency"]
    if c["n_compared"]:
        print(f"双判官一致性：{c['agreement'] * 100:.1f}%"
              f"（关键词过/LLM不过 {c['kw_pass_llm_fail']}，关键词不过/LLM过 {c['kw_fail_llm_pass']}）")

    if r["badcases"]:
        print(f"\nbadcase（{len(r['badcases'])} 条，已存档可回归）：")
        for b in r["badcases"]:
            print(f"  - [{b['id']}] {b['question']} -> {'; '.join(b['fail_reasons'])}")


def _gate(r, min_intent, min_answer, min_recall):
    """CI 门禁：返回 (passed, failures 列表)。"""
    fails = []
    s = r["summary"]
    if s["intent_acc"] * 100 < min_intent:
        fails.append(f"意图准确率 {s['intent_acc'] * 100:.1f}% < {min_intent}%")
    if s["answer_overall_rate"] * 100 < min_answer:
        fails.append(f"回答通过率 {s['answer_overall_rate'] * 100:.1f}% < {min_answer}%")
    if min_recall is not None and s["recall_at_k"] < min_recall:
        fails.append(f"recall@5 {s['recall_at_k']:.3f} < {min_recall}")
    return not fails, fails


def main():
    parser = argparse.ArgumentParser(description="电商咨询 Agent 评测（测评中台 CLI）")
    parser.add_argument("--judge", choices=["both", "keyword", "llm"], default="both")
    parser.add_argument("--mock", action="store_true", help="强制 MockLLM（回答为检索基线）")
    parser.add_argument("--no-save", action="store_true", help="不存档结果")
    parser.add_argument("--ci", action="store_true", help="CI 门禁模式（低于阈值退出非 0）")
    parser.add_argument("--cases", default=None, help="自定义用例文件路径")
    parser.add_argument("--compare", nargs=2, metavar=("RUN_A", "RUN_B"), default=None,
                        help="对比两轮结果，例如 --compare 20261227-180000 20261227-181000")
    parser.add_argument("--list", action="store_true", help="列出历史评测")
    args = parser.parse_args()

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))

    if args.list:
        for run in list_runs():
            s = run["summary"]
            print(f"{run['run_id']}  {run['created_at']}  mode={s.get('mode')} judge={s.get('judge')} "
                  f"recall={s.get('recall_at_k')} mrr={s.get('mrr')} intent={s.get('intent_acc')} "
                  f"answer={s.get('answer_overall_rate')} badcases={s.get('badcase_count')}")
        return 0

    if args.compare:
        a, b = (load_run(x) for x in args.compare)
        comp = compare_runs(a, b)
        print(f"对比 {args.compare[0]} -> {args.compare[1]}")
        for m in comp["metrics"]:
            delta = m["delta"]
            ds = f"{delta:+.4f}" if isinstance(delta, float) else "—"
            print(f"  {m['metric']:<18} {m['a']} -> {m['b']}  ({ds})")
        print(f"  修复：{comp['fixed'] or '无'}")
        print(f"  退化：{comp['regressed'] or '无'}")
        print(f"  仍失败：{comp['still_fail'] or '无'}  仍通过：{comp['still_pass_count']}")
        return 0

    cases = None
    if args.cases:
        cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    result = run_full(config, cases=cases, judge_mode=args.judge,
                      mock=args.mock, save=not args.no_save)
    print_result(result)

    if args.ci:
        min_intent = float(os.environ.get("EVAL_MIN_INTENT_RATE", "100"))
        min_answer = float(os.environ.get("EVAL_MIN_ANSWER_RATE", "100"))
        min_recall = os.environ.get("EVAL_MIN_RECALL")
        min_recall = float(min_recall) if min_recall else None
        ok, fails = _gate(result, min_intent, min_answer, min_recall)
        if ok:
            print(f"\n[CI] 门禁通过（意图≥{min_intent}% 回答≥{min_answer}%"
                  + (f" recall≥{min_recall}" if min_recall is not None else "") + "）")
            return 0
        print("\n[CI] 门禁未通过：")
        for f in fails:
            print(f"  - {f}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
