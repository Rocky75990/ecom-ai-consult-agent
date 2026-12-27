# -*- coding: utf-8 -*-
"""
v2 知识库与 BM25 检索器。

相比 v1 的「二元组 + n/df 加权」：
1. 换成标准 BM25（TF 饱和 + 文档长度归一化 + log-IDF），
   解决 v1 里「稀有词权重过高、常见词被过度压低、文档长度被忽略」的问题。
2. 增加 rerank：标题命中加分 + 整串命中加分。
3. 每个片段有稳定 doc_id，评测才能标注 query -> doc 计算 recall@k。

说明：SQLite FTS5 默认分词对中文不友好（不切词），所以这里直接手写 BM25，
公式更透明、更好讲清楚；生产环境可换成 Milvus/pgvector 或自建倒排索引。
"""
import hashlib
import json
import math
import re
import sqlite3
import threading
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
DB_PATH = BASE / "knowledge.db"


def _norm(s: str) -> str:
    """只保留中文、字母、数字并小写。"""
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", s.lower())


def _bigrams(s: str):
    """返回二元组列表（保留重复，用于统计词频 tf）。"""
    s = _norm(s)
    if len(s) < 2:
        return [s] if s else []
    return [s[i:i + 2] for i in range(len(s) - 1)]


def parse_manual(path: Path, source="manual"):
    text = path.read_text(encoding="utf-8")
    chunks = []
    for block in text.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        lines = [l.strip() for l in block.split("\n") if l.strip()]
        head, body = lines[0], lines[1:]
        section = head.strip("【】")
        # 若主体都是「键：值」行，则每一行独立成块（检索粒度更细）
        if body and all(("：" in l) or (":" in l) for l in body):
            for l in body:
                key = re.split(r"[：:]", l, 1)[0].strip()
                chunks.append({"source": source, "category": "spec", "title": key, "content": l})
        else:
            chunks.append({"source": source, "category": "spec", "title": section, "content": " ".join(body)})
    return chunks


def parse_faq(path: Path):
    chunks = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        content = item["a"]
        product = (item.get("product") or "").strip()
        # FAQ 跨商品共用同一 source；用商品名前缀区分，避免「T3 的 App」误命中 T5 的 FAQ。
        if product and product not in content:
            content = f"{product}｜{content}"
        chunks.append({"source": "faq", "category": "faq",
                       "title": item["title"], "content": content})
    return chunks


def parse_policy(path: Path):
    chunks = []
    for item in json.loads(path.read_text(encoding="utf-8")):
        chunks.append({"source": "policy", "category": "policy", "title": item["title"], "content": item["content"]})
    return chunks


def load_synonyms(path):
    """加载同义词别名：{doc_id: "别名1 别名2"}，用于检索时的数据治理（召回）。"""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


SYNONYMS = load_synonyms(BASE / "data" / "synonyms.json")

# 兼容历史 doc_id：manual.txt / manual_powerbank.txt 是最早的两份语料，
# 其余 manual_*.txt 用文件名做 source（如 manual_t5:蓝牙版本）。
LEGACY_MANUAL_SOURCES = {
    "manual.txt": "manual",
    "manual_powerbank.txt": "powerbank",
}


def _manual_files():
    """自动发现 data/ 下所有 manual*.txt（新增商品只需加文件，不改加载代码）。"""
    return sorted((BASE / "data").glob("manual*.txt"))


def _manual_product_name(chunks):
    """从「品名」块解析商品名，用于给每个切片补商品上下文。

    多商品语料里「蓝牙版本：5.3」本身不含商品名，切片不做商品标注会让
    「HiTune T5 蓝牙版本」无法区分同标题的 T3/T5 文档。
    """
    for c in chunks:
        if c["title"] == "品名":
            parts = re.split(r"[：:]", c["content"], 1)
            if len(parts) == 2 and parts[1].strip():
                return parts[1].strip()
    return ""


def _annotate_manual_product(chunks):
    name = _manual_product_name(chunks)
    if not name:
        return chunks
    for c in chunks:
        if c["title"] != "品名" and name not in c["content"]:
            c["content"] = f"{name}｜{c['content']}"
    return chunks


def load_corpus_chunks():
    """解析 data/ 全量语料（说明书自动发现 + FAQ + 政策），供 BM25/数据中台共用。"""
    chunks = []
    for p in _manual_files():
        source = LEGACY_MANUAL_SOURCES.get(p.name, p.stem)
        chunks += _annotate_manual_product(parse_manual(p, source=source))
    chunks += parse_faq(BASE / "data" / "faq.json")
    chunks += parse_policy(BASE / "data" / "policy.json")
    return chunks


class BM25Retriever:
    def __init__(self, db_path=DB_PATH, auto_seed=True, k1=1.5, b=0.75):
        # check_same_thread=False：服务化（FastAPI 线程池）下连接会被别的线程复用，
        # 否则报 "SQLite objects created in a thread can only be used in that same thread"
        # （与 SessionStore 同一类坑）。写操作统一走 self._lock，避免并发写互相踩。
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.k1, self.b = k1, b
        self._lock = threading.Lock()
        self._init_schema()
        if auto_seed:
            self.refresh()
        self._build_index()

    def _init_schema(self):
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS knowledge(
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                doc_id TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL,
                category TEXT NOT NULL,
                title TEXT NOT NULL,
                content TEXT NOT NULL,
                content_hash TEXT
            )
            """
        )
        # 老库迁移：没有 content_hash 列就补上
        cols = [r[1] for r in self.conn.execute("PRAGMA table_info(knowledge)").fetchall()]
        if "content_hash" not in cols:
            self.conn.execute("ALTER TABLE knowledge ADD COLUMN content_hash TEXT")
        # v5.1 数据中台：知识库版本 + 入库时间（血缘/追溯）
        if "version" not in cols:
            self.conn.execute("ALTER TABLE knowledge ADD COLUMN version TEXT")
        if "ingested_at" not in cols:
            self.conn.execute("ALTER TABLE knowledge ADD COLUMN ingested_at TEXT")
        self.conn.commit()

    def _load_chunks(self):
        return load_corpus_chunks()

    @staticmethod
    def _hash(text):
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def seed(self):
        """全量重建（清空后全量插入）。增量更新请用 refresh()。"""
        with self._lock:
            self.conn.execute("DELETE FROM knowledge")
            self.conn.commit()
            chunks = self._load_chunks()
            for c in chunks:
                doc_id = f"{c['source']}:{c['title']}"
                self.conn.execute(
                    "INSERT INTO knowledge(doc_id, source, category, title, content, content_hash) VALUES(?,?,?,?,?,?)",
                    (doc_id, c["source"], c["category"], c["title"], c["content"],
                     self._hash(f"{c['title']}\n{c['content']}")),
                )
            self.conn.commit()
            self._build_index()
        return len(chunks)

    def refresh(self):
        """增量索引（文档 Hash + 热更新）：只增删改 hash 变化的 chunk。

        对比「数据文件解析出的 chunk」与「库里已存的 chunk_hash」：
        - 新增 doc_id -> INSERT
        - hash 变化  -> UPDATE
        - 消失的 doc_id -> DELETE
        返回 {added, updated, deleted, changed}；changed=True 时自动重建内存索引。
        """
        with self._lock:
            return self._refresh_locked()

    def _refresh_locked(self):
        new_map = {}
        for c in self._load_chunks():
            doc_id = f"{c['source']}:{c['title']}"
            new_map[doc_id] = (c, self._hash(f"{c['title']}\n{c['content']}"))
        old_map = {r["doc_id"]: (r["content_hash"] or "")
                   for r in self.conn.execute("SELECT doc_id, content_hash FROM knowledge").fetchall()}
        added = updated = deleted = 0
        added_ids, updated_ids, deleted_ids = [], [], []
        for doc_id, (c, h) in new_map.items():
            if doc_id not in old_map:
                self.conn.execute(
                    "INSERT INTO knowledge(doc_id, source, category, title, content, content_hash) VALUES(?,?,?,?,?,?)",
                    (doc_id, c["source"], c["category"], c["title"], c["content"], h),
                )
                added += 1
                added_ids.append(doc_id)
            elif old_map[doc_id] != h:
                self.conn.execute(
                    "UPDATE knowledge SET source=?, category=?, title=?, content=?, content_hash=? WHERE doc_id=?",
                    (c["source"], c["category"], c["title"], c["content"], h, doc_id),
                )
                updated += 1
                updated_ids.append(doc_id)
        for doc_id in old_map:
            if doc_id not in new_map:
                self.conn.execute("DELETE FROM knowledge WHERE doc_id=?", (doc_id,))
                deleted += 1
                deleted_ids.append(doc_id)
        self.conn.commit()
        changed = bool(added or updated or deleted)
        if changed:
            self._build_index()
        return {"added": added, "updated": updated, "deleted": deleted, "changed": changed,
                "added_ids": added_ids, "updated_ids": updated_ids, "deleted_ids": deleted_ids}

    def count(self):
        return self.conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]

    def close(self):
        """释放 SQLite 连接（测试/热替换时用，避免 Windows 文件句柄占用）。"""
        try:
            self.conn.close()
        except Exception:
            pass

    # ---- 数据中台：版本化增量入库 ----
    def apply_chunks(self, chunks, version):
        """把外部解析出的 chunk 增量写入知识库（按 doc_id + content_hash 对比）。

        - 新增 doc_id -> INSERT（带版本号/入库时间）
        - 内容变化   -> UPDATE（刷新 hash + 版本号）
        - 没变化     -> 不动（幂等，重复入库无副作用）
        返回 {added, updated, unchanged, total}；写库后自动重建内存索引。
        """
        with self._lock:
            return self._apply_chunks_locked(chunks, version)

    def _apply_chunks_locked(self, chunks, version):
        old = {r["doc_id"]: (r["content_hash"] or "")
               for r in self.conn.execute("SELECT doc_id, content_hash FROM knowledge").fetchall()}
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        added = updated = unchanged = 0
        added_ids, updated_ids = [], []
        for c in chunks:
            doc_id = c.get("doc_id") or f"{c['source']}:{c['title']}"
            h = self._hash(f"{c['title']}\n{c['content']}")
            if doc_id not in old:
                self.conn.execute(
                    "INSERT INTO knowledge(doc_id, source, category, title, content, content_hash, version, ingested_at) "
                    "VALUES(?,?,?,?,?,?,?,?)",
                    (doc_id, c["source"], c.get("category", "doc"), c["title"], c["content"], h, version, now),
                )
                added += 1
                added_ids.append(doc_id)
            elif old[doc_id] != h:
                self.conn.execute(
                    "UPDATE knowledge SET source=?, category=?, title=?, content=?, content_hash=?, version=?, ingested_at=? "
                    "WHERE doc_id=?",
                    (c["source"], c.get("category", "doc"), c["title"], c["content"], h, version, now, doc_id),
                )
                updated += 1
                updated_ids.append(doc_id)
            else:
                unchanged += 1
        self.conn.commit()
        self._build_index()
        return {"added": added, "updated": updated, "unchanged": unchanged, "total": len(chunks),
                "added_ids": added_ids, "updated_ids": updated_ids}

    def kb_status(self):
        """知识库状态：总量 + 按版本/来源统计（血缘可追溯）。"""
        total = self.conn.execute("SELECT COUNT(*) FROM knowledge").fetchone()[0]
        versions = [dict(r) for r in self.conn.execute(
            "SELECT COALESCE(version, '(无版本)') AS version, COUNT(*) AS n, MAX(ingested_at) AS latest "
            "FROM knowledge GROUP BY version ORDER BY latest DESC").fetchall()]
        sources = [dict(r) for r in self.conn.execute(
            "SELECT source, COUNT(*) AS n FROM knowledge GROUP BY source ORDER BY n DESC").fetchall()]
        return {"total": total, "versions": versions, "sources": sources}

    def kb_fingerprint(self):
        """知识库指纹：版本集合 + 总量（供答案缓存按 KB 版本失效，入库/重建后自动 miss）。"""
        st = self.kb_status()
        parts = "|".join(sorted(f"{v['version']}:{v['n']}" for v in st["versions"]))
        return f"n={st['total']}|{parts}"

    def _all(self):
        return self.conn.execute("SELECT doc_id, source, category, title, content FROM knowledge").fetchall()

    def _build_index(self):
        """构建 BM25 所需统计量：每文档 tf、文档频率 df、平均文档长度。"""
        self.docs = []
        self.df = {}
        total_len = 0
        for r in self._all():
            aliases = SYNONYMS.get(r["doc_id"], "")
            text = f"{r['title']} {r['content']} {aliases}"
            toks = _bigrams(text)
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            for t in tf:
                self.df[t] = self.df.get(t, 0) + 1
            self.docs.append({
                "doc_id": r["doc_id"], "source": r["source"], "category": r["category"],
                "title": r["title"], "content": r["content"], "aliases": aliases,
                "tf": tf, "len": len(toks),
            })
            total_len += len(toks)
        self.n = len(self.docs)
        self.avgdl = total_len / self.n if self.n else 0.0

    def _scored(self, query, allowed_sources=None):
        """返回 [(score, doc)]，按分数降序，只含 score>0 的文档（供混合检索复用）。

        allowed_sources：可选的元数据过滤（如只看当前商品的说明书 + FAQ + 政策）。
        """
        qtoks = set(_bigrams(query))
        if not qtoks:
            return []
        n, avgdl = self.n, self.avgdl
        scored = []
        for d in self.docs:
            if allowed_sources is not None and d["source"] not in allowed_sources:
                continue
            score = 0.0
            for t in qtoks:
                df = self.df.get(t, 0)
                f = d["tf"].get(t, 0)
                if df == 0 or f == 0:
                    continue
                idf = math.log((n - df + 0.5) / (df + 0.5) + 1.0)
                # BM25：TF 饱和 + 文档长度归一化
                score += idf * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * d["len"] / avgdl))
            if score <= 0:
                continue
            # rerank：标题命中加分 + 整串命中加分
            title_bigrams = set(_bigrams(d["title"]))
            score += 1.0 * sum(1 for t in qtoks if t in title_bigrams)
            if _norm(query) in _norm(d["title"] + d["content"]):
                score += 2.0
            scored.append((score, d))
        scored.sort(key=lambda x: -x[0])
        return scored

    def search(self, query, top_k=5, allowed_sources=None):
        return [
            {
                "doc_id": d["doc_id"], "source": d["source"],
                "title": d["title"], "content": d["content"],
                "score": round(s, 3),
            }
            for s, d in self._scored(query, allowed_sources=allowed_sources)[:top_k]
        ]
