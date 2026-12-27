# -*- coding: utf-8 -*-
"""向量库抽象单测（vectorstore.py）：FAISS 重建/检索、Milvus 缺依赖降级。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vectorstore import FAISSVectorStore, MilvusVectorStore, build_vectorstore  # noqa: E402


def test_faiss_rebuild_and_search():
    vs = FAISSVectorStore()
    assert vs.ready is False
    # 两个正交基向量 + 查询 = 第二个基向量
    vs.rebuild(["a", "b"], [[1.0, 0.0], [0.0, 1.0]])
    assert vs.ready is True
    out = vs.search([0.0, 1.0], k=2)
    assert out["b"] > 0.99
    assert "a" not in out or out["a"] < 1e-6  # 正交 → 分数为 0 被过滤


def test_faiss_search_when_not_ready():
    vs = FAISSVectorStore()
    assert vs.search([1.0, 0.0], 5) == {}


def test_faiss_topk_respects_k():
    vs = FAISSVectorStore()
    vs.rebuild(["a", "b", "c"], [[1.0, 0, 0], [0.9, 0.1, 0], [0.8, 0.2, 0]])
    out = vs.search([1.0, 0, 0], k=2)
    assert len(out) == 2
    assert "a" in out


def test_milvus_missing_dep_raises():
    try:
        MilvusVectorStore()
    except RuntimeError as e:
        assert "pymilvus" in str(e)
    else:
        # 若环境装了 pymilvus 也没关系：构造不应崩
        pass


def test_build_vectorstore_milvus_falls_back_to_faiss():
    # 本机无 pymilvus → 降级 faiss（与 embedding/rerank 同一哲学）
    vs = build_vectorstore({"retrieval": {"vectorstore": {"provider": "milvus"}}})
    assert vs.name == "faiss"


def test_build_vectorstore_default_faiss():
    assert build_vectorstore({}).name == "faiss"
