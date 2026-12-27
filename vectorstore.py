# -*- coding: utf-8 -*-
"""中间件 · 向量库抽象（vectorstore.py）。

provider:
- faiss ：IndexFlatIP 精确检索（47 条 → 百万级前够用，L2 归一化后内积=余弦）；
- milvus：pymilvus（可选依赖；没装/连不上自动降级 faiss 并打警告）。

统一接口（HybridRetriever 依赖的最小面）：
- rebuild(ids, vecs)：全量重建索引；
- search(qvec, k)   ：返回 {doc_id: score}，按分降序；
- ready             ：索引是否就绪（未就绪时 hybrid 走暴力余弦兜底）。

为什么抽这一层：FLAT 是精确但 O(N) 的；百万级要 HNSW/IVF（Milvus 内建），
业务代码（hybrid.py）不感知后端差异 —— 「FAISS vs Milvus，为什么」是面试高频题。
"""
import os

import numpy as np

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


class BaseVectorStore:
    name = "base"
    ready = False

    def rebuild(self, ids, vecs):
        raise NotImplementedError

    def search(self, qvec, k):
        raise NotImplementedError


class FAISSVectorStore(BaseVectorStore):
    name = "faiss"

    def __init__(self):
        self._index = None
        self._ids = []

    @property
    def ready(self):
        return self._index is not None

    def rebuild(self, ids, vecs):
        self._ids = list(ids)
        self._index = None
        if vecs and HAS_FAISS:
            mat = np.asarray(vecs, dtype="float32")
            faiss.normalize_L2(mat)  # L2 归一化后内积 = 余弦
            self._index = faiss.IndexFlatIP(mat.shape[1])
            self._index.add(mat)

    def search(self, qvec, k):
        if not self.ready:
            return {}
        k = max(1, min(k, self._index.ntotal))
        q = np.asarray([qvec], dtype="float32")
        faiss.normalize_L2(q)
        scores, idxs = self._index.search(q, k)
        out = {}
        for s, i in zip(scores[0], idxs[0]):
            if i < 0 or s <= 0:
                continue
            out[self._ids[i]] = float(s)
        return out


class MilvusVectorStore(BaseVectorStore):
    """Milvus 后端（pymilvus 可选依赖）：生产百万级用 HNSW/IVF 索引。

    演示语义：一个 collection，rebuild 时删旧插新（demo 规模；生产做分段/别名切换）。
    """
    name = "milvus"

    def __init__(self, host="localhost", port="19530", collection="ecom_kb",
                 dim=1024, metric="IP"):
        try:
            from pymilvus import MilvusClient, DataType
        except ImportError:
            raise RuntimeError("milvus provider 需要 pymilvus（pip install pymilvus）")
        self._MilvusClient = MilvusClient
        self._DataType = DataType
        self.host, self.port = host, port
        self.collection = collection
        self.dim = dim
        self.metric = metric
        self._client = None
        self._ready = False

    @property
    def ready(self):
        return self._ready

    def _connect(self):
        if self._client is None:
            self._client = self._MilvusClient(uri=f"http://{self.host}:{self.port}")
        return self._client

    def rebuild(self, ids, vecs):
        if not vecs:
            self._ready = False
            return
        client = self._connect()
        if client.has_collection(self.collection):
            client.drop_collection(self.collection)
        client.create_collection(
            collection_name=self.collection,
            dimension=len(vecs[0]),
            metric_type=self.metric,
        )
        mat = np.asarray(vecs, dtype="float32")
        mat = mat / np.linalg.norm(mat, axis=1, keepdims=True)  # IP 指标需要归一化
        rows = [{"id": i, "vector": mat[i].tolist()} for i in range(len(ids))]
        client.insert(self.collection, rows)
        client.load_collection(self.collection)
        self._ready = True

    def search(self, qvec, k):
        if not self._ready:
            return {}
        q = np.asarray(qvec, dtype="float32")
        q = q / (np.linalg.norm(q) or 1.0)
        res = self._connect().search(
            collection_name=self.collection,
            data=[q.tolist()],
            limit=k,
            search_params={"metric_type": self.metric, "params": {"nprobe": 10}},
        )
        out = {}
        for hit in (res[0] if res else []):
            did = hit.get("id")
            score = float(hit.get("distance", 0.0))
            if score > 0:
                out[str(did)] = score
        return out


def build_vectorstore(config):
    """按配置构建：milvus 缺依赖/连不上时降级 faiss（与 embedding/rerank 同一降级哲学）。"""
    cfg = config.get("retrieval", {}).get("vectorstore", {}) or {}
    provider = os.environ.get("VECTORSTORE_PROVIDER", cfg.get("provider", "faiss")).strip()
    if provider == "milvus":
        try:
            return MilvusVectorStore(
                host=cfg.get("host", "localhost"), port=cfg.get("port", 19530),
                collection=cfg.get("collection", "ecom_kb"), dim=cfg.get("dim", 1024),
            )
        except RuntimeError as e:
            print(f"[vectorstore] 警告：{e}，降级为 faiss（精确检索）")
    return FAISSVectorStore()
