# -*- coding: utf-8 -*-
"""混合检索：BM25（稀疏）+ 向量（稠密）。

两种融合方式（config.retrieval.fusion）：
- "rrf"      ：倒数排名融合，final = α/(k+r_dense) + (1-α)/(k+r_bm25)。
               对两路分数尺度免疫，是默认值。
- "weighted" ：两路各自 min-max 归一后加权，final = α*cos + (1-α)*bm25_norm。
               保留了旧行为，但归一方式从「除以最高分」改为 min-max，避免尺度失真。

每条结果同时暴露三个量，便于下游做阈值判定：
- score：融合分（只用于排序）
- norm ：融合分在本次候选内做 min-max，落在 [0,1]，用于看相对置信度
- bm25 ：原始 BM25 分（可跨查询比较）
- dense：原始余弦相似度

未启用向量时（embedding.name 以 "none" 开头）自动退化为纯 BM25。
"""
import math

import numpy as np

from vectorstore import FAISSVectorStore


def _cosine(a, b):
    if not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def _minmax(values):
    """dict[doc_id -> 分值] 做 min-max 归一；只有一个值时记 1.0。"""
    if not values:
        return {}
    lo, hi = min(values.values()), max(values.values())
    if hi - lo < 1e-9:
        return {k: 1.0 for k in values}
    return {k: (v - lo) / (hi - lo) for k, v in values.items()}


class HybridRetriever:
    def __init__(self, bm25, embedding, alpha=0.7, fusion="rrf", rrf_k=60, vector_store=None):
        self.bm25 = bm25
        self.embedding = embedding
        self.alpha = alpha          # 向量那一路的权重
        self.fusion = fusion
        self.rrf_k = rrf_k
        # 向量库抽象：faiss（默认）/ milvus（可选），后端差异对业务透明
        self.vector_store = vector_store or FAISSVectorStore()
        self.dense_enabled = not str(getattr(embedding, "name", "none")).startswith("none")
        self._by_id = {d["doc_id"]: d for d in bm25.docs}
        self._doc_vecs = None
        self._vec_by_id = {}
        if self.dense_enabled:
            self.reload()

    @staticmethod
    def _doc_text(d):
        return f"{d['title']} {d['content']} {d.get('aliases', '')}"

    def _rebuild_vectorstore(self):
        self._doc_vecs = [self._vec_by_id[d["doc_id"]] for d in self.bm25.docs]
        self.vector_store.rebuild([d["doc_id"] for d in self.bm25.docs], self._doc_vecs)

    def reload(self, changed_ids=None):
        """热更新：只重嵌新增/变化的文档，删掉消失的，重建 FAISS（未变化的复用旧向量）。"""
        self._by_id = {d["doc_id"]: d for d in self.bm25.docs}
        if not self.dense_enabled:
            return
        current = set(self._by_id)
        for did in list(self._vec_by_id):
            if did not in current:
                del self._vec_by_id[did]
        changed = set(changed_ids or [])
        need = [d for d in self.bm25.docs
                if d["doc_id"] not in self._vec_by_id or d["doc_id"] in changed]
        if need:
            for d, v in zip(need, self.embedding.embed([self._doc_text(d) for d in need])):
                self._vec_by_id[d["doc_id"]] = v
        self._rebuild_vectorstore()

    def _build_doc_vectors(self):
        # 兼容旧入口：全量构建
        self._vec_by_id = {}
        self.reload()

    @property
    def mode(self):
        return f"hybrid({self.fusion})" if self.dense_enabled else "bm25"

    def _dense_scores(self, query, top_m=None):
        """返回 {doc_id: 余弦相似度}：向量库检索（faiss/milvus），未就绪则暴力余弦兜底。"""
        qvec = self.embedding.embed([query])[0]
        if self.vector_store.ready:
            k = top_m or len(self.bm25.docs)
            return self.vector_store.search(qvec, k)
        out = {}
        for i, d in enumerate(self.bm25.docs):
            c = max(0.0, _cosine(qvec, self._doc_vecs[i]))
            if c > 0:
                out[d["doc_id"]] = c
        return out

    def search(self, query, top_k=5, allowed_sources=None):
        if allowed_sources is None:
            bm_scored = self.bm25._scored(query)      # [(score, doc)] 已按分降序
        else:
            bm_scored = self.bm25._scored(query, allowed_sources=allowed_sources)
        bm_score = {d["doc_id"]: s for s, d in bm_scored}
        bm_rank = {d["doc_id"]: i for i, (_, d) in enumerate(bm_scored, start=1)}

        dense_score, dense_rank = {}, {}
        if self.dense_enabled and self._doc_vecs:
            dense_score = self._dense_scores(query)
            if allowed_sources is not None:
                dense_score = {did: s for did, s in dense_score.items()
                               if self._by_id[did]["source"] in allowed_sources}
            for i, did in enumerate(sorted(dense_score, key=lambda k: -dense_score[k]), start=1):
                dense_rank[did] = i

        ids = set(bm_score) | set(dense_score)
        if not ids:
            return []

        if self.fusion == "rrf":
            k = self.rrf_k
            fused = {}
            for did in ids:
                s = 0.0
                if did in bm_rank:
                    s += (1 - self.alpha) / (k + bm_rank[did])
                if did in dense_rank:
                    s += self.alpha / (k + dense_rank[did])
                fused[did] = s
        else:  # weighted
            bm_norm = _minmax(bm_score)
            de_norm = _minmax(dense_score)
            fused = {
                did: (1 - self.alpha) * bm_norm.get(did, 0.0) + self.alpha * de_norm.get(did, 0.0)
                for did in ids
            }

        norm = _minmax(fused)
        ranked = sorted(ids, key=lambda did: -fused[did])[:top_k]
        out = []
        for did in ranked:
            d = self._by_id[did]
            out.append({
                "doc_id": did,
                "source": d["source"],
                "title": d["title"],
                "content": d["content"],
                "score": round(fused[did], 6),
                "norm": round(norm[did], 4),
                "bm25": round(bm_score.get(did, 0.0), 3),
                "dense": round(dense_score.get(did, 0.0), 4),
            })
        return out

    def search_union(self, query, m=15, allowed_sources=None):
        """召回并集：BM25 top-m ∪ 向量 top-m（保序去重），交给下游 rerank 精排。

        相比 search() 的「两路融合后取 top-k」，并集保证「某一路强命中、另一路弱」的
        文档（如精确术语「尺寸」「型号」）不会被稀释出候选，让 rerank 有机会救回。
        """
        if allowed_sources is None:
            bm_top = [d["doc_id"] for _, d in self.bm25._scored(query)[:m]]
        else:
            bm_top = [d["doc_id"] for _, d in
                      self.bm25._scored(query, allowed_sources=allowed_sources)[:m]]
        dense_top = []
        if self.dense_enabled and self._doc_vecs:
            # 过滤开启时先取全量候选再过滤，避免 top-m 全被其他商品占满。
            top_m = None if allowed_sources is not None else m
            dense_scores = self._dense_scores(query, top_m=top_m)
            if allowed_sources is not None:
                dense_scores = {did: s for did, s in dense_scores.items()
                                if self._by_id[did]["source"] in allowed_sources}
            dense_top = [did for did, _ in sorted(
                dense_scores.items(), key=lambda kv: -kv[1]
            )[:m]]
        union = list(dict.fromkeys(bm_top + dense_top))
        return [self._by_id[did] for did in union]
