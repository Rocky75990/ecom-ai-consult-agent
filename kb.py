# -*- coding: utf-8 -*-
"""数据中台 · 知识库管理门面（kb.py）。

- ingest_path()：把外部文档（txt/docx/pdf/md/html）解析成 chunk 后版本化入库；
- rebuild_from_config()：用「切片参数」（chunk_size / overlap）重新切数据文件并升级版本，
  老版本 chunk 保留在库里（version 字段区分），可追溯/可回滚；
- status()：总量 + 版本 + 来源统计（血缘）；
- chunk_ab()：切片策略 A/B —— 用同一批用例对比不同切片参数的检索 recall，
  「切片怎么选」不再拍脑袋，而是数据说话。

说明：重切/入库只改 knowledge 表 + 内存索引；向量索引由 hybrid.reload() 按需热更新。
"""
import json
import shutil
import tempfile
import time
from pathlib import Path

from db import (LEGACY_MANUAL_SOURCES, BM25Retriever, DB_PATH,
                _annotate_manual_product, _manual_files, load_corpus_chunks,
                parse_faq, parse_manual, parse_policy)
from ingest import build_chunks_from_file

DATA_DIR = Path(__file__).resolve().parent / "data"


class KnowledgeBase:
    def __init__(self, db_path=DB_PATH, auto_seed=True):
        self.bm25 = BM25Retriever(db_path=db_path, auto_seed=auto_seed)

    @classmethod
    def wrap(cls, bm25):
        """复用现有检索器（如运行中 Agent 的 bm25）：入库后内存索引原地生效。"""
        kb = cls.__new__(cls)
        kb.bm25 = bm25
        return kb

    # ---- 状态 ----
    def status(self):
        return self.bm25.kb_status()

    # ---- 数据文件切片参数（来自 config，可覆盖）----
    @staticmethod
    def _data_chunks(chunk_size=0, overlap=0):
        """用给定切片参数重新解析 data/ 目录（chunk_size=0 沿用键值行细粒度默认）。

        说明书自动发现、商品上下文标注、FAQ 商品前缀都复用 db.load_corpus_chunks，
        避免数据中台重切后丢掉新商品/新 FAQ（之前这里是硬编码旧 4 个文件）。
        """
        if not chunk_size:
            return load_corpus_chunks()
        chunks = []
        step = max(1, chunk_size - overlap)
        for p in _manual_files():
            source = LEGACY_MANUAL_SOURCES.get(p.name, p.stem)
            flat = []
            for c in parse_manual(p, source=source):
                text = c["content"]
                if len(text) <= chunk_size:
                    flat.append(c)
                    continue
                # 超长键值行再硬切；用 #n 保证 doc_id 唯一。
                for i in range(0, len(text), step):
                    piece = text[i:i + chunk_size]
                    if piece.strip():
                        flat.append(dict(c, title=f"{c['title']}#{i // step + 1}",
                                         content=piece))
            chunks += _annotate_manual_product(flat)
        chunks += parse_faq(DATA_DIR / "faq.json")
        chunks += parse_policy(DATA_DIR / "policy.json")
        return chunks

    # ---- 入库 ----
    def ingest_path(self, path, source=None, chunk_size=0, overlap=0, version=None):
        """解析外部文档 → 版本化入库（增量，幂等）。"""
        chunks = build_chunks_from_file(path, source=source,
                                        chunk_size=chunk_size, overlap=overlap)
        if not chunks:
            raise RuntimeError(f"{path} 没有解析出任何内容块")
        version = version or f"ingest-{time.strftime('%Y%m%d-%H%M%S')}"
        stats = self.bm25.apply_chunks(chunks, version)
        stats["version"] = version
        return stats

    def rebuild_from_config(self, chunk_size=200, overlap=40, version=None):
        """用新切片参数重切 data/ 目录并升级版本（老 chunk 保留，可对比/回滚）。"""
        chunks = self._data_chunks(chunk_size=chunk_size, overlap=overlap)
        version = version or f"rebuild-{chunk_size}-{overlap}-{time.strftime('%Y%m%d%H%M%S')}"
        stats = self.bm25.apply_chunks(chunks, version)
        stats["version"] = version
        return stats

    # ---- 切片 A/B ----
    @staticmethod
    def chunk_ab(configs, cases=None, top_k=5):
        """对比不同切片参数的检索 recall@5 / MRR（纯 BM25，快速且可复现）。

        configs: [{"name": "默认键值行", "chunk_size": 0, "overlap": 0}, ...]
        返回每个配置的 {name, n_chunks, recall, mrr}。
        """
        try:
            from eval.engine import evaluate_retrieval
        except ImportError:  # pragma: no cover
            from engine import evaluate_retrieval

        cases = cases or json.loads((DATA_DIR.parent / "eval" / "cases.json").read_text(encoding="utf-8"))

        class _Bm25Only:
            def __init__(self, docs):
                self.docs = docs

            def search(self, q, top_k=5):
                return [{"doc_id": d["doc_id"]} for d in self.docs[:top_k]]

        results = []
        for cfg in configs:
            # 独立临时库做对比，绝不碰业务 knowledge.db
            tmp = Path(tempfile.mkdtemp()) / "ab.db"
            kb = KnowledgeBase(db_path=tmp, auto_seed=False)
            try:
                chunks = kb._data_chunks(chunk_size=cfg.get("chunk_size", 0), overlap=cfg.get("overlap", 0))
                kb.bm25.apply_chunks(chunks, version=f"ab-{cfg['name']}")
                # 纯 BM25 检索器算 recall（不进混合检索，避免 embedding 耗时）
                metrics = evaluate_retrieval(kb.bm25, cases, top_k=top_k)
                results.append({
                    "name": cfg["name"],
                    "chunk_size": cfg.get("chunk_size", 0),
                    "overlap": cfg.get("overlap", 0),
                    "n_chunks": len(chunks),
                    "recall": metrics["recall_at_k"],
                    "mrr": metrics["mrr"],
                })
            finally:
                kb.bm25.close()
                shutil.rmtree(tmp.parent, ignore_errors=True)
        return results
