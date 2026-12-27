# -*- coding: utf-8 -*-
"""混合检索单测（hybrid.py）：RRF / 加权融合 / 并集召回 / 无向量退化。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from hybrid import HybridRetriever, _minmax  # noqa: E402

# 每个文档一个标准基向量；query 向量分量 = 期望的余弦排名（单调一致即可）
BASIS = {"t1": [1.0, 0.0, 0.0], "t2": [0.0, 1.0, 0.0], "t3": [0.0, 0.0, 1.0]}


class _FakeEmbedding:
    name = "fake:emb"

    def __init__(self, query_vec):
        self.query_vec = query_vec

    def embed(self, texts):
        out = []
        for t in texts:
            if t.startswith("q"):
                out.append(self.query_vec)
            else:
                key = next((k for k in BASIS if t.startswith(k)), "t1")
                out.append(BASIS[key])
        return out


class _NoneEmbedding:
    name = "none"


class _FakeBM25:
    def __init__(self, docs, scored):
        self.docs = docs  # [{doc_id, title, content, aliases}]
        self._scored_map = scored  # query -> [(score, doc)]

    def _scored(self, query):
        return self._scored_map.get(query, [])


DOCS = [
    {"doc_id": "d1", "title": "t1", "content": "c1", "aliases": "", "source": "fake"},
    {"doc_id": "d2", "title": "t2", "content": "c2", "aliases": "", "source": "fake"},
    {"doc_id": "d3", "title": "t3", "content": "c3", "aliases": "", "source": "fake"},
]


def _bm25_map(scores):
    # 与真实 BM25 一致：score<=0 的文档不出现在 _scored 结果里
    return [(s, d) for s, d in zip(scores, DOCS) if s > 0]


def test_minmax():
    assert _minmax({}) == {}
    assert _minmax({"a": 5}) == {"a": 1.0}
    assert _minmax({"a": 0, "b": 10}) == {"a": 0.0, "b": 1.0}


def test_rrf_fusion_ranks_union():
    """BM25: d1>d2；向量: d2>d3 → RRF 并集三者都在，d2 因两路上榜排第一。"""
    bm = _FakeBM25(DOCS, {"q": _bm25_map([10, 5, 0])})
    emb = _FakeEmbedding([0.0, 0.9, 0.8])  # 向量路：d2 > d3
    ret = HybridRetriever(bm, emb, alpha=0.5, fusion="rrf", rrf_k=60)
    docs = ret.search("q", top_k=3)
    ids = [d["doc_id"] for d in docs]
    assert set(ids) == {"d1", "d2", "d3"}
    assert ids[0] == "d2"
    for d in docs:  # 每条都暴露 bm25 / dense / score / norm
        assert "bm25" in d and "dense" in d and "score" in d and "norm" in d


def test_weighted_fusion():
    bm = _FakeBM25(DOCS, {"q": _bm25_map([10, 5, 0])})
    emb = _FakeEmbedding([0.9, 0.0, 0.8])  # 向量路：d1 > d3
    ret = HybridRetriever(bm, emb, alpha=0.5, fusion="weighted")
    docs = ret.search("q", top_k=3)
    assert docs[0]["doc_id"] == "d1"  # 两路都强


def test_no_embedding_degrades_to_bm25():
    bm = _FakeBM25(DOCS, {"q": _bm25_map([10, 5, 0])})
    ret = HybridRetriever(bm, _NoneEmbedding(), alpha=0.7)
    assert ret.mode == "bm25"
    docs = ret.search("q", top_k=3)
    assert [d["doc_id"] for d in docs] == ["d1", "d2"]


def test_search_union_dedupes():
    bm = _FakeBM25(DOCS, {"q": _bm25_map([10, 5, 0])})
    emb = _FakeEmbedding([0.9, 0.0, 0.8])
    ret = HybridRetriever(bm, emb, alpha=0.5)
    union = ret.search_union("q", m=2)
    ids = [d["doc_id"] for d in union]
    assert len(ids) == len(set(ids))  # 保序去重
    assert ids[0] == "d1"
    assert "d3" in ids  # 只在向量路上榜的也能进候选（给 rerank 救回的机会）
