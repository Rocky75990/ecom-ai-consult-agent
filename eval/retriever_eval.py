# -*- coding: utf-8 -*-
"""检索评测：recall@k / precision@k / MRR。

只对带 gold_docs 标注的用例生效（那些本就应该检索到答案的题）。
这是「评测对象分离」的落地：检索器单独评，不混进回答质量。

用法：python eval/retriever_eval.py
"""
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from env import load_env  # noqa: E402
load_env()


def evaluate(retriever, cases, top_k=5, catalog=None):
    """检索评测；传入 catalog 时先用与 Agent 相同的指代消解/短型号补全 query。"""
    from catalog import filter_docs_for_item, resolve_query

    rows = []
    for c in cases:
        gold = c.get("gold_docs", [])
        if not gold:
            continue
        query = c.get("retrieval_query") or c["question"]
        item = None
        allowed = None
        if catalog and not c.get("retrieval_query"):
            query, item = resolve_query(c["question"], c.get("history"), catalog)
            if item and item.get("source"):
                # 与生产 Agent 一致：多商品语料下只检索当前商品说明书 + FAQ + 政策。
                allowed = {item["source"], "faq", "policy"}
        candidate_k = max(top_k, 12)
        if allowed is not None:
            try:
                docs = retriever.search(query, candidate_k, allowed_sources=allowed)
            except TypeError:  # 兼容旧/测试用 retriever（无 metadata filter）
                docs = retriever.search(query, candidate_k)
            docs = filter_docs_for_item(docs, item)[:top_k]
        else:
            docs = retriever.search(query, top_k)
        retrieved_ids = [d["doc_id"] for d in docs]
        inter = set(gold) & set(retrieved_ids)
        recall = len(inter) / len(gold)
        precision = len(inter) / top_k
        rr = 0.0
        for i, did in enumerate(retrieved_ids, start=1):
            if did in gold:
                rr = 1.0 / i
                break
        rows.append({
            "id": c["id"], "question": c["question"],
            "recall": recall, "precision": precision, "rr": rr,
            "gold": gold, "retrieved": retrieved_ids,
        })
    return rows


def summarize(rows):
    if not rows:
        return
    n = len(rows)
    avg = lambda key: sum(r[key] for r in rows) / n
    print(f"检索评测（{n} 条带标注用例，top_k=5）：")
    print(f"  recall@5   = {avg('recall'):.3f}")
    print(f"  precision@5= {avg('precision'):.3f}")
    print(f"  MRR        = {avg('rr'):.3f}")
    bad = [r for r in rows if r["recall"] < 1.0]
    if bad:
        print("  召回不全的用例：")
        for r in bad:
            print(f"    - [{r['id']}] {r['question']}")
            print(f"        期望: {r['gold']}")
            print(f"        召回: {r['retrieved']}")


def main():
    from db import BM25Retriever
    from embedding import build_embedding
    from hybrid import HybridRetriever

    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    rc = config.get("retrieval", {})
    bm25 = BM25Retriever(k1=rc.get("k1", 1.5), b=rc.get("b", 0.75))
    emb = build_embedding(config)
    retriever = HybridRetriever(
        bm25, emb,
        alpha=rc.get("alpha", 0.7),
        fusion=rc.get("fusion", "rrf"),
        rrf_k=rc.get("rrf_k", 60),
    )
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf-8"))

    print(f"embedding={emb.name}  fusion={retriever.mode}  切片={bm25.count()}")
    summarize(evaluate(retriever, cases, top_k=rc.get("top_k", 5),
                       catalog=config.get("catalog")))


if __name__ == "__main__":
    main()
