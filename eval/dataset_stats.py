# -*- coding: utf-8 -*-
"""数据集与测评集体检：python eval/dataset_stats.py

输出（可直接贴进面试项目 README / 数据集卡）：
1. 知识库切片数、商品数、来源/类别分布；
2. 测评集用例数、带 gold 标注数、意图/分层/商品覆盖；
3. 数据质量校验：ID 唯一、gold 文档存在、required/forbidden 不冲突、历史消息角色合法。

发现质量问题退出码 1，可用于 CI 的数据门禁。
"""
import json
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from db import load_corpus_chunks  # noqa: E402

VALID_INTENTS = {"spec", "policy", "price", "complaint", "recommend", "unknown"}


def validate(cases, doc_ids):
    errors = []
    ids = Counter(c.get("id") for c in cases)
    for cid, n in ids.items():
        if not cid:
            errors.append("存在缺少 id 的用例")
        elif n > 1:
            errors.append(f"ID 重复：{cid}（{n} 次）")
    for c in cases:
        cid = c.get("id", "?")
        if c.get("intent") not in VALID_INTENTS:
            errors.append(f"{cid}: 非法 intent={c.get('intent')!r}")
        if not (c.get("question") or "").strip():
            errors.append(f"{cid}: question 为空")
        if not c.get("slice"):
            errors.append(f"{cid}: 缺少 slice 分层")
        for did in c.get("gold_docs", []):
            if did not in doc_ids:
                errors.append(f"{cid}: gold_doc 不存在：{did}")
        req = set(c.get("required_keywords") or [])
        forb = set(c.get("forbidden_keywords") or [])
        overlap = req & forb
        if overlap:
            errors.append(f"{cid}: required/forbidden 冲突：{sorted(overlap)}")
        for h in c.get("history", []):
            if h.get("role") not in ("user", "assistant"):
                errors.append(f"{cid}: 历史消息 role 非法：{h.get('role')!r}")
    return errors


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))
    chunks = load_corpus_chunks()
    doc_ids = {f"{c['source']}:{c['title']}" for c in chunks}
    catalog = config.get("catalog", [])

    errors = validate(cases, doc_ids)
    print(f"知识库：{len(chunks)} 个切片 | {len(catalog)} 个商品 | "
          f"{len({c['source'] for c in chunks})} 个来源 | {len(doc_ids)} 个唯一 doc_id")
    print("来源分布：" + "、".join(
        f"{k}={v}" for k, v in Counter(c["source"] for c in chunks).most_common()))
    print()
    print(f"测评集：{len(cases)} 条 | 带 gold {sum(1 for c in cases if c.get('gold_docs'))} 条 | "
          f"唯一 gold 文档 {len({d for c in cases for d in c.get('gold_docs', [])})} 个 | "
          f"带多轮历史 {sum(1 for c in cases if c.get('history'))} 条")
    print("意图分布：" + "、".join(
        f"{k}={v}" for k, v in Counter(c["intent"] for c in cases).most_common()))
    print("分层分布：" + "、".join(
        f"{k}={v}" for k, v in Counter(c["slice"] for c in cases).most_common()))
    print("商品覆盖：" + "、".join(
        f"{k}={v}" for k, v in Counter(c["product"] for c in cases).most_common()))
    print()
    if errors:
        print(f"[FAIL] 数据质量校验未通过（{len(errors)} 项）：")
        for e in errors:
            print("  -", e)
        return 1
    print("[OK] 数据质量校验通过：ID 唯一 / gold 文档存在 / 关键词不冲突 / 分层齐全 / 历史合法")
    return 0


if __name__ == "__main__":
    sys.exit(main())
