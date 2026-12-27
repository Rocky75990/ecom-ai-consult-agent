# -*- coding: utf-8 -*-
"""
v4 咨询 Agent：在 v3 基础上加「记忆/状态工程化 + 可观测」。

新增能力（相比 v3.6）：
1. 真指代消解：问题里没有商品名（如「那它多重」）时，从会话历史解析「它」指代哪个商品。
2. 跨会话画像：从对话里抽取「预算」等用户属性，存进 user_profile，新会话自动召回。
3. checkpoint：会话消息持久化到 SQLite，可断点恢复。
4. 可观测：每轮记录耗时 / token / 成本（trace），可算单位会话成本。
"""
import json
import os
import re
import time

from catalog import filter_docs_for_item, find_product, resolve_query
from db import BM25Retriever
from evidence import evidence_sufficient
from compress import compress_history_layered, extract_profile_llm
from llm import build_llm
from router import IntentRouter
from hybrid import HybridRetriever
from workflow import Workflow
from recommend import RecommendAgent
from factory import default_factory
from skills import SkillRegistry

HANDOFF_MSG = "已为您转接人工客服，请稍候（将保留当前对话上下文）。"
REJECT_MSG = "抱歉，我目前无法回答这个问题。"

PRODUCTS = ("耳机", "充电宝")
BUDGET_RE = re.compile(r"预算\s*(\d+)")

# 成本估算常量（演示用，非精确计费）
CHARS_PER_TOKEN = 1.5          # 中文约 1.5 字符/token
PRICE_IN = 1.0                 # 输入 ¥/百万 token
PRICE_OUT = 2.0                # 输出 ¥/百万 token


class ConsultAgent:
    def __init__(self, config, db=None, store=None, force_mock=False):
        self.config = config
        self.llm = build_llm(config, force_mock=force_mock)
        bm25 = db or BM25Retriever(
            k1=config.get("retrieval", {}).get("k1", 1.5),
            b=config.get("retrieval", {}).get("b", 0.75),
        )
        self.factory = default_factory()
        self.embedding = self.factory.build("embedding", config)
        self.retriever = HybridRetriever(
            bm25, self.embedding, alpha=config.get("retrieval", {}).get("alpha", 0.7)
        )
        self.reranker = self.factory.build("rerank", config)
        self.router = IntentRouter(config)
        self.top_k = config.get("retrieval", {}).get("top_k", 5)
        self.cand_k = config.get("retrieval", {}).get("cand_k", 10)
        self.rerank_threshold = config.get("rerank", {}).get("threshold", 0.5)
        self.price = config.get("price", {"value": "199 元"})
        # 商品目录与品类从 catalog 派生（不再硬编码），价格/指代消解/推荐共用
        self.catalog = config.get("catalog", [])
        self._by_name = {p.get("name"): p for p in self.catalog}
        self.products = tuple(dict.fromkeys(
            p.get("category") for p in self.catalog if p.get("category")
        )) or PRODUCTS
        self.store = store or self.factory.build("store", config)
        self.cache = self.factory.build("cache", config)
        # 中间件：消息队列（异步 trace 落库，config.mq.enabled 才启用）+ 观测门面（默认 noop）
        self.mq = self.factory.build("mq", config) if config.get("mq", {}).get("enabled") else None
        self.tracer = self.factory.build("tracer", config)
        self.recommend = RecommendAgent(config)
        self.skills = self._build_skills()
        # 记忆/压缩用的 LLM 配置（与 rerank 共用 DeepSeek）
        rcfg = config.get("rerank", {})
        self.llm_url = rcfg.get("url", "")
        self.llm_key = os.environ.get("LLM_RERANK_API_KEY", "").strip()
        self.llm_model = rcfg.get("model", "deepseek-chat")
        self.max_context_tokens = config.get("memory", {}).get("max_context_tokens", 800)
        self._workflow = self._build_workflow()

    # ---- 工作流定义 ----
    def _build_skills(self):
        """Skill 注册表：意图 -> skill -> workflow 入口节点。"""
        reg = SkillRegistry()
        reg.register("rag", "检索知识库回答商品参数/规格/政策问题", ["spec", "policy", "unknown"], "retrieve")
        reg.register("price", "查询商品价格", ["price"], "price")
        reg.register("recommend", "按品类和用户画像预算推荐商品", ["recommend"], "recommend")
        reg.register("handoff", "投诉/退款/售后转人工", ["complaint"], "handoff")
        return reg

    def tool_list(self):
        """工具列表（可直接给 LLM 做 Function Calling 定义）。"""
        return self.skills.describe()

    def refresh_kb(self):
        """增量索引 + 热更新：只重嵌新增/变化的 chunk（未变化的复用旧向量）。"""
        stats = self.retriever.bm25.refresh()
        if stats.get("changed"):
            changed_ids = stats.get("added_ids", []) + stats.get("updated_ids", [])
            self.retriever.reload(changed_ids=changed_ids)
        return stats

    def _build_workflow(self):
        wf = Workflow("consult")
        wf.add_node("route", self._route)
        wf.add_node("retrieve", self._retrieve)
        wf.add_node("rerank", self._rerank)
        wf.add_node("generate", self._generate)
        wf.add_node("price", self._price)
        wf.add_node("handoff", self._handoff)
        wf.add_node("recommend", self._recommend)
        wf.add_edge("START", "route")
        wf.add_conditional_edges("route", lambda s: s["workflow"])
        wf.add_edge("retrieve", "rerank")
        wf.add_edge("rerank", "generate")
        wf.add_edge("price", "END")
        wf.add_edge("handoff", "END")
        wf.add_edge("recommend", "END")
        wf.add_edge("generate", "END")
        return wf

    # ---- 记忆：指代消解 + 商品跟踪 ----
    def _resolve(self, question, history):
        """解析当前商品与检索 query（逻辑集中在 catalog.resolve_query）。"""
        query, item = resolve_query(question, history, self.catalog)
        return query, (item.get("name") if item else None)

    def _filter_docs_for_product(self, docs, product_name):
        """按当前商品过滤证据：保留该商品说明书、通用政策、该商品 FAQ。

        多商品语料下这一步很关键：问 T3 的 App 时不能把 T5 的 FAQ 当证据。
        无商品上下文（chitchat / 跨品类问题）时不收窄，保留全部候选。
        """
        item = self._by_name.get(product_name)
        return filter_docs_for_item(docs, item)

    # ---- 记忆：跨会话画像抽取（LLM 多属性，正则兜底）----
    def _extract_profile(self, question):
        if self.llm_url and self.llm_key:
            try:
                profile = extract_profile_llm(question, self.llm_url, self.llm_key, self.llm_model)
                if profile:
                    return profile
            except Exception:
                pass
        m = BUDGET_RE.search(question)
        return {"预算": f"{m.group(1)} 元以内"} if m else {}

    # ---- 节点 ----
    def _route(self, s):
        s["intent"] = self.router.route(s["question"], s.get("history"))
        skill = self.skills.match_intent(s["intent"])
        if skill is None:
            skill = self.skills.match_intent("unknown")
        s["skill"] = skill.name
        s["workflow"] = skill.entry
        return s

    def _price_value(self, product):
        """按当前商品取参考价（catalog），没有指代商品时退回 config.price 兜底。"""
        item = self._by_name.get(product)
        if item is None and product:
            item = find_product(product, self.catalog)
        if item:
            price = item.get("price")
            if isinstance(price, (int, float)):
                return f"{price} 元"
            if price:
                return str(price)
        return self.price.get("value", "199 元")

    def _price(self, s):
        msg = f"- [来源: 价格工具(mock)] 参考价格：{self._price_value(s.get('current_product'))}"
        budget = s.get("profile", {}).get("预算")
        if budget:
            msg += f"（在您的预算 {budget}）"
        msg += "（演示用 mock 数据，实际以下单页为准）"
        s["answer"] = msg
        return s

    def _handoff(self, s):
        s["answer"] = HANDOFF_MSG
        return s

    def _recommend(self, s):
        # 多 Agent 之一：委托 RecommendAgent（导购），复用画像做预算过滤
        s["answer"] = self.recommend.run(s["question"], s.get("history"), s.get("profile"))
        return s

    def _retrieve(self, s):
        query = s.get("retrieval_query", s["question"])
        item = self._by_name.get(s.get("current_product"))
        allowed = ({item["source"], "faq", "policy"} if item and item.get("source")
                   else None)
        docs = self.retriever.search_union(query, m=self.cand_k,
                                            allowed_sources=allowed)
        s["docs"] = self._filter_docs_for_product(docs, s.get("current_product"))
        return s

    def _rerank(self, s):
        query = s.get("retrieval_query", s["question"])
        s["docs"] = self.reranker.rerank(query, s["docs"], top_n=self.top_k)
        if self.reranker.name != "none":
            s["docs"] = [d for d in s["docs"] if d.get("rerank_score", 0) >= self.rerank_threshold]
        return s

    def _generate(self, s):
        docs = s.get("docs") or []
        # 拒答门禁：无证据、未知意图，或 reranker 降级时没有「问题属性 ↔ 证据」
        # 的词面命中，都不允许把沾边文档当答案回显。真实 LLM reranker 可用时
        # 已经用 rerank_score 阈值过滤，这里不重复拦截。
        if not docs or s.get("intent") == "unknown":
            s["docs"] = []
            s["answer"] = REJECT_MSG
            return s
        if self.reranker.name == "none" and not evidence_sufficient(
                s["question"], docs, self.catalog):
            s["docs"] = []
            s["answer"] = REJECT_MSG
            return s
        evidence = self._format_evidence(docs)
        s["answer"] = self.llm.answer(s["question"], evidence, s.get("history"))
        return s

    def _format_evidence(self, docs):
        return "\n".join(f"- [来源: {d['doc_id']}] {d['content']}" for d in docs)

    # ---- 可观测：token/成本估算 ----
    @staticmethod
    def _estimate_tokens(text):
        return len(text or "") / CHARS_PER_TOKEN

    def _trace(self, session_id, state, latency_ms):
        if not session_id:
            return
        evidence = " ".join(d.get("content", "") for d in state.get("docs", []))
        tokens_in = self._estimate_tokens(state["question"]) + self._estimate_tokens(evidence)
        tokens_out = self._estimate_tokens(state.get("answer", ""))
        cost = tokens_in / 1e6 * PRICE_IN + tokens_out / 1e6 * PRICE_OUT
        meta = {
            "intent": state.get("intent"),
            "skill": state.get("skill"),
            "product": state.get("current_product"),
            "profile": state.get("profile", {}),
            "latency_ms": round(latency_ms, 1),
            "tokens_in": round(tokens_in),
            "tokens_out": round(tokens_out),
            "cost_yuan": round(cost, 6),
        }
        if self.mq is not None:
            # 异步落库：热路径只发队列，sink 线程写存储（trace 丢了不影响主流程）
            self.mq.publish("trace", {"session_id": session_id, "node": "answer", "meta": meta})
        else:
            self.store.add_trace(session_id, "answer", meta)

    # ---- 入口 ----
    def answer(self, question, history=None, session_id=None, user_id=None, _collect=None):
        """统一入口。_collect 传入 dict 时回填本轮检索证据 {"docs": [...]}（评测判官用）。"""
        # 观测：每轮回答一个 span（默认 noop，配 langfuse 时上报意图/耗时/成本）
        with self.tracer.span("answer", question=question, session_id=session_id):
            return self._answer_impl(question, history, session_id, user_id, _collect)

    def _cache_key(self, question, profile):
        """答案缓存键：问题 + 用户画像 + 知识库指纹。

        修复两个问题：
        - 画像不同（预算等）的答案不再串（原来只按问题缓存）；
        - 知识库入库/重切版本后指纹变化，旧缓存自动失效（原 key 不含 KB 版本）。
        """
        prof = "|".join(f"{k}={v}" for k, v in sorted((profile or {}).items()))
        try:
            kb = self.retriever.bm25.kb_fingerprint()
        except Exception:
            kb = ""
        return f"{question}||profile:{prof}||kb:{kb}"

    def _answer_impl(self, question, history, session_id, user_id, _collect):
        # 跨会话画像先取（缓存键要带用户维度）
        profile = self.store.get_profile(user_id) if user_id else {}

        # 答案缓存：单轮无上下文时，重复问题直接命中（key 含画像 + KB 版本）
        cacheable = session_id is None and not history
        cache_key = None
        if cacheable:
            cache_key = self._cache_key(question, profile)
            cached = self.cache.get_answer(cache_key)
            if cached:
                # 缓存里存 JSON：{answer, docs, meta}；命中时恢复证据与 meta，
                # 否则二次请求拿不到 intent/product，LLM 判官也拿不到检索证据。
                try:
                    payload = json.loads(cached)
                except (TypeError, json.JSONDecodeError):
                    payload = None
                if isinstance(payload, dict) and "answer" in payload:
                    if _collect is not None:
                        _collect["docs"] = payload.get("docs", [])
                        meta = dict(payload.get("meta") or {})
                        meta["cached"] = True
                        _collect["meta"] = meta
                    return payload["answer"]
                return cached

        t0 = time.time()

        # checkpoint：没传 history 时从会话缓存（Redis）恢复
        if history is None and session_id:
            history = self.cache.get_messages(session_id)

        # 上下文压缩：分层压缩（L1 最近轮原文 + L2 摘要 + L3 再摘要）
        history = compress_history_layered(
            history or [], max_tokens=self.max_context_tokens,
            url=self.llm_url, api_key=self.llm_key, model=self.llm_model,
        )

        # 指代消解
        query, product = self._resolve(question, history)

        state = {
            "question": question,
            "retrieval_query": query,
            "history": history or [],
            "profile": profile,
            "current_product": product,
            "answer": "",
        }
        state = self._workflow.run(state)
        answer = state.get("answer", REJECT_MSG)
        answer_meta = {
            "intent": state.get("intent"),
            "skill": state.get("skill"),
            "product": state.get("current_product"),
            "latency_ms": round((time.time() - t0) * 1000, 1),
        }

        if _collect is not None:  # 证据采集（评测判官需要看检索证据）
            _collect["docs"] = state.get("docs", []) or []
            _collect["meta"] = answer_meta

        # 可观测 + 持久化
        self._trace(session_id, state, (time.time() - t0) * 1000)
        if session_id:
            self.cache.push_message(session_id, "user", question)
            self.cache.push_message(session_id, "assistant", answer)
        if user_id:
            for k, v in self._extract_profile(question).items():
                self.store.set_profile(user_id, k, v)

        # 答案缓存写入（单轮）：结构化 payload，命中时可恢复证据与 meta。
        if cacheable:
            self.cache.set_answer(cache_key, json.dumps({
                "answer": answer,
                "docs": state.get("docs", []) or [],
                "meta": answer_meta,
            }, ensure_ascii=False))

        return answer

    def run(self, question, history=None, profile=None):
        """统一 Agent 接口（Harness 调度用）。consult 不依赖 profile（跨会话走 user_id）。"""
        return self.answer(question, history)
