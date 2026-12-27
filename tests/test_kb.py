# -*- coding: utf-8 -*-
"""数据中台 · 知识库管理单测（db.apply_chunks / kb.KnowledgeBase）：版本化入库、幂等、切片 A/B。"""
import contextlib
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import BM25Retriever  # noqa: E402
from kb import KnowledgeBase  # noqa: E402


@contextlib.contextmanager
def tmpdir():
    d = Path(tempfile.mkdtemp())
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


CHUNKS = [
    {"source": "s1", "category": "doc", "title": "续航", "content": "7 小时"},
    {"source": "s1", "category": "doc", "title": "重量", "content": "4.3g"},
]


def test_apply_chunks_add_then_idempotent():
    with tmpdir() as d:
        ret = BM25Retriever(db_path=d / "k.db", auto_seed=False)
        try:
            s1 = ret.apply_chunks(CHUNKS, version="v1")
            assert s1["added"] == 2 and s1["unchanged"] == 0
            s2 = ret.apply_chunks(CHUNKS, version="v2")  # 相同内容 → 幂等
            assert s2["added"] == 0 and s2["unchanged"] == 2
            assert ret.count() == 2
        finally:
            ret.close()


def test_apply_chunks_update_on_content_change():
    with tmpdir() as d:
        ret = BM25Retriever(db_path=d / "k.db", auto_seed=False)
        try:
            ret.apply_chunks(CHUNKS, version="v1")
            changed = dict(CHUNKS[0], content="7.5 小时")
            s = ret.apply_chunks([changed], version="v2")
            assert s["updated"] == 1 and s["added"] == 0
            assert s["updated_ids"] == ["s1:续航"]
        finally:
            ret.close()


def test_kb_status_versions():
    with tmpdir() as d:
        ret = BM25Retriever(db_path=d / "k.db", auto_seed=False)
        try:
            ret.apply_chunks(CHUNKS, version="v1")
            ret.apply_chunks([dict(CHUNKS[1], content="4.4g")], version="v2")
            status = ret.kb_status()
            assert status["total"] == 2
            versions = {v["version"]: v["n"] for v in status["versions"]}
            assert versions["v1"] == 1 and versions["v2"] == 1
        finally:
            ret.close()


def test_knowledgebase_ingest_path_md():
    with tmpdir() as d:
        p = d / "新说明.md"
        p.write_text("# 参数\n- 蓝牙版本：5.3\n- 续航时间：7小时\n", encoding="utf-8")
        kb = KnowledgeBase(db_path=d / "k.db", auto_seed=False)
        try:
            stats = kb.ingest_path(str(p), source="新说明", version="manual-v2")
            assert stats["added"] >= 1
            assert stats["version"] == "manual-v2"
            status = kb.status()
            assert status["total"] == stats["added"]
            assert "manual-v2" in [v["version"] for v in status["versions"]]
        finally:
            kb.bm25.close()


def test_chunk_ab_compares_configs():
    """切片 A/B：不同参数得到不同 chunk 数与 recall，纯 BM25 快速可复现。"""
    configs = [
        {"name": "默认键值行", "chunk_size": 0, "overlap": 0},
        {"name": "200/40", "chunk_size": 200, "overlap": 40},
    ]
    results = KnowledgeBase.chunk_ab(configs)
    assert len(results) == 2
    assert results[0]["n_chunks"] > 0
    assert all(0.0 <= r["recall"] <= 1.0 for r in results)
    # 键值行细粒度切片对「参数题」的召回通常不差于粗切
    assert results[0]["recall"] >= results[1]["recall"] - 0.05
