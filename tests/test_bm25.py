# -*- coding: utf-8 -*-
"""BM25 / 知识库单测（db.py）：分词、解析、打分、增量索引。"""
import contextlib
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from db import _norm, _bigrams, parse_manual, parse_faq, BM25Retriever  # noqa: E402


@contextlib.contextmanager
def tmpdir():
    """临时目录，退出时尽力清理（Windows 下残留句柄不再打断测试）。"""
    d = Path(tempfile.mkdtemp())
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_norm_keeps_cjk_alnum_lowercases():
    assert _norm("HiTune-T3 耳机！") == "hitunet3耳机"


def test_bigrams_short_text():
    assert _bigrams("ab") == ["ab"]
    assert _bigrams("a") == ["a"]
    assert _bigrams("") == []


def test_bigrams_full():
    assert _bigrams("abc") == ["ab", "bc"]


def test_bigrams_chinese():
    assert "蓝牙" in _bigrams("蓝牙版本")


def test_parse_manual_sections():
    txt = "【核心参数】\n蓝牙版本：5.3\n续航时间：约7小时\n\n【包装】\n耳机、充电盒\n"
    with tmpdir() as d:
        p = d / "t_manual.txt"
        p.write_text(txt, encoding="utf-8")
        chunks = parse_manual(p)
        # 键值行独立成块
        ids = [c["title"] for c in chunks]
        assert "蓝牙版本" in ids and "续航时间" in ids and "包装" in ids


def test_parse_faq():
    with tmpdir() as d:
        p = d / "t_faq.json"
        p.write_text('[{"title": "续航时间", "a": "约7小时"}]', encoding="utf-8")
        chunks = parse_faq(p)
        assert chunks[0]["title"] == "续航时间"


def test_bm25_real_corpus_retrieval():
    """用真实数据文件做冒烟：查询「蓝牙版本」应命中 5.3 的文档。"""
    with tmpdir() as d:
        ret = BM25Retriever(db_path=d / "k.db", auto_seed=True)
        try:
            assert ret.count() > 20
            docs = ret.search("耳机蓝牙版本是多少", top_k=3)
            assert docs, "应该能检索到文档"
            joined = " ".join(doc["content"] for doc in docs)
            assert "5.3" in joined
        finally:
            ret.close()


def test_bm25_incremental_refresh():
    """增量索引：数据没变时 refresh 幂等（changed=False）。"""
    with tmpdir() as d:
        ret = BM25Retriever(db_path=d / "k.db", auto_seed=True)
        try:
            n0 = ret.count()
            stats = ret.refresh()
            assert stats["changed"] is False
            assert stats == {"added": 0, "updated": 0, "deleted": 0, "changed": False,
                             "added_ids": [], "updated_ids": [], "deleted_ids": []}
            assert ret.count() == n0
        finally:
            ret.close()


def test_bm25_score_ordering():
    with tmpdir() as d:
        ret = BM25Retriever(db_path=d / "k.db", auto_seed=True)
        try:
            docs = ret.search("降噪深度", top_k=5)
            scores = [doc["score"] for doc in docs]
            assert scores == sorted(scores, reverse=True)
            assert any("30dB" in doc["content"] for doc in docs)
        finally:
            ret.close()
