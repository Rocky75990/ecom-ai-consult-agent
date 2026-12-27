# 架构说明

## 1. 总览

系统是一个「电商商品咨询」RAG + 多 Agent 应用：面向绿联 HiTune T3 蓝牙耳机 / P5 充电宝，
提供规格、政策、价格、投诉、导购推荐五类问答，并配套**测评中台**（评测/回归）、**数据中台**（知识库版本化入库）
和可替换的**中间件抽象**（消息队列 / 向量库 / 观测 / LLM 客户端）。

```mermaid
flowchart LR
  subgraph FE["前端 web/（React 18 + TS + Vite SPA）"]
    C1[对话 SSE]
    C2[评测看板]
    C3[知识库]
    C4[标注]
  end

  subgraph API["FastAPI app.py（鉴权/限流/CORS/日志）"]
    CHAT["/chat /chat/stream /sessions"]
    EVALR["/eval/*"]
    KBR["/kb/*"]
    CASER["/cases/*"]
  end
  C1 --> CHAT
  C2 --> EVALR
  C3 --> KBR
  C4 --> CASER

  CHAT --> AGENT["ConsultAgent<br/>（自研 Workflow 状态机）"]
  subgraph AGENT
    R["IntentRouter<br/>规则 → LLM 语义兜底"]
    R -->|rag| RET["HybridRetriever"]
    RET --> RR["LLMReranker<br/>（bge-reranker 可选）"]
    RR --> GEN["OpenAILLM / MockLLM"]
    R -->|price| P["价格工具"]
    R -->|recommend| REC["RecommendAgent"]
    R -->|complaint| H["转人工"]
  end

  RET --> BM["BM25（SQLite / 手写 bigram）"]
  RET --> VS["VectorStore（FAISS / Milvus）"]
  AGENT --> STORE["Store（SQLite / MySQL）<br/>messages / profile / traces"]
  AGENT --> CACHE["Cache（L1 LRU + L2 Redis / fakeredis）"]
  AGENT --> MQOBJ["MQ（memory / Kafka）<br/>异步 trace 落库"]
  AGENT --> OBS["Tracer（none / Langfuse）"]

  HARNESS["LangGraph Harness<br/>多 Agent 调度 / checkpoint / 热插拔"] -.-> AGENT

  subgraph EVAL["测评中台 eval/"]
    RUN["run.py"] --> ENG["engine.py"]
    ENG --> KJ["关键词判官"]
    ENG --> LJ["LLM 判官（四维 rubric）"]
    ENG --> RES["results/runs/*.json"]
    SVC["service.py（后台任务）"] --> ENG
  end
  EVALR --> SVC

  subgraph KBP["数据中台"]
    ING["ingest.py 解析/切片"] --> KB["kb.py 版本化入库"]
    KB --> BM
  end
  KBR --> KB
```

## 2. 请求生命周期（POST /chat/stream）

1. **鉴权 + 限流**：可选 API Key（`X-API-Key`）、滑动窗口限流（`RATE_LIMIT_RPM`，默认 60/min）。
2. **缓存**：单轮无上下文时，缓存 key = `问题 + 用户画像 + 知识库指纹`；画像或 KB 版本变化即失效。
3. **会话恢复**：`session_id` 存在时从缓存层取最近消息（多轮上下文）。
4. **上下文压缩**：超过 token 预算时分层压缩 —— L1 最近轮原文 / L2 摘要 / L3 再摘要。
5. **画像召回**：`user_id` → 跨会话画像（预算等）。
6. **指代消解**：问题未提商品时从历史解析商品（「那它多重」），并把商品名并入检索 query。
7. **意图路由**：关键词规则（recommend / complaint / price / policy / spec）→ 未命中时 LLM 语义分类 → 兜底走 RAG。
8. **Skill 分派**：`rag(retrieve)` / `price` / `handoff` / `recommend`。
9. **检索**：BM25 top-m ∪ 向量 top-m 并集（保序去重）→ 避免单路强命中被融合稀释。
10. **重排**：LLM 判官逐段打 0~1 相关性分（阈值 0.5 过滤），只保留真正回答问题的证据。
11. **生成**：证据 + 问题 → LLM（Mock 模式直接回显证据），无证据则明确拒答。
12. **可观测 + 持久化**：trace（意图 / skill / 商品 / 耗时 / token / 成本）落库或经 MQ 异步落库；会话写回缓存；画像抽取入库。

## 3. 检索链路

| 环节 | 实现 | 关键点 |
|---|---|---|
| 分词 | 中文 bigram（`_bigrams`） | 不依赖分词库，可复现、好解释 |
| 稀疏检索 | 手写 BM25（k1=1.5，b=0.75，log-IDF，TF 饱和 + 文档长度归一化） | 标题命中 + 整串命中加分；同义词表提升召回 |
| 稠密检索 | bge-m3（本地 sentence-transformers）→ FAISS IndexFlatIP | L2 归一化后内积 = 余弦；Milvus 为可选后端 |
| 融合 | 默认 RRF（`final = α/(k+r_dense) + (1-α)/(k+r_bm25)`，α=0.7，k=60），可选 min-max 加权 | 对两路分数尺度免疫 |
| 候选召回 | `search_union`：BM25 top-m ∪ 向量 top-m | 把「参数题/精确术语」救回给 rerank |
| 重排 | LLM-as-Judge 逐段打分（0~1），阈值 0.5；备选 bge-reranker API | 突破字面匹配上限 |

## 4. Agent 编排

- **单 Agent（consult）**：`workflow.py` 自研迷你状态机（节点 + 条件边 + 死循环保护），
  表达 route → retrieve → rerank → generate / price / handoff / recommend 的流程。
- **多 Agent**：`harness.py` 用 LangGraph `StateGraph` 调度 consult / recommend，
  支持 `SqliteSaver` checkpoint（断点恢复）与运行期 Agent 热插拔。
- **Skill 注册表**：`skills.py` 维护 intent → skill → workflow 入口，`tool_list()` 可直接作为
  Function Calling 的工具定义。

## 5. 记忆与状态

| 层 | 位置 | 说明 |
|---|---|---|
| 短时记忆 | 缓存层（Redis list / SQLite messages） | 会话内多轮 |
| 长时记忆 | `user_profile` 表 | 跨会话画像（预算等），LLM / 正则抽取 |
| 压缩 | `compress.py` | 分层上下文压缩（L1/L2/L3） |
| 观测 | `traces` 表 / Langfuse | 每轮意图、耗时、token、成本 |
| 断点 | LangGraph SqliteSaver | 多 Agent 会话状态 |

## 6. 评测中台

- **三对象分开评测**：检索（recall@k / precision@k / MRR）、意图（准确率）、回答（关键词判官 + LLM 判官）。
- **双判官**：关键词判官确定性检查 + LLM 四维 rubric（准确性 / 完整性 / 相关性 / 引用合规）；
  LLM 判官不可用时自动降级为关键词单轨，并记录原因。
- **证据透传**：判官收到检索证据，才能判断「引用是否真实存在」。
- **结果存档**：`eval/results/runs/{run_id}.json`（含 summary / badcases / per_case / kb 版本）。
- **回归对比**：`--compare A B` 输出指标 delta + 修复 / 退化 / 仍失败用例。
- **服务化**：`POST /eval/run` 后台跑批、`/eval/status`、`/eval/runs`、`/eval/report/{id}`、`/eval/compare`。
- **CI 门禁**：离线基线（纯 BM25 + Mock + 关键词判官）阈值可配。

## 7. 数据中台

- **解析**（纯标准库）：txt / docx（zip + XML）/ pdf（FlateDecode + UTF-16BE 文本层）/ md / html。
- **切片**：段落优先聚合，超长硬切 + overlap；`chunk_size` / `overlap` 参数化。
- **版本化**：`knowledge` 表含 `version` / `ingested_at`；按 `doc_id + content_hash` 增量 upsert（幂等）；
  `kb_fingerprint()` 供答案缓存失效。
- **切片 A/B**：`POST /kb/chunk-ab` 用同一批用例对比不同切片参数的 recall / MRR。
- **标注闭环**：前端标注页勾选 gold_docs → 回写 `eval/cases.json` → 评测 → badcase → 再标注。

## 8. 中间件抽象（可选依赖 + 优雅降级）

| 抽象 | 默认 | 可选 | 失败行为 |
|---|---|---|---|
| Embedding | 本地 bge-m3 | API（OpenAI 兼容） | 回退纯 BM25 |
| 向量库 | FAISS IndexFlatIP | Milvus（pymilvus） | 回退 FAISS |
| 重排 | LLM 判官（DeepSeek） | bge-reranker API | 回退 None（不重排） |
| 消息队列 | 内存线程队列 | Kafka（confluent-kafka） | 回退 memory |
| 观测 | Noop | Langfuse | 回退 noop |
| 缓存 | 真实 Redis | fakeredis | 回退 memory + 分层 LRU |
| 存储 | SQLite | MySQL（pymysql） | — |
| LLM 客户端 | 公共 client（重试/退避） | — | 4xx 不重试，网络/429/5xx 重试 |

## 9. 部署拓扑

```mermaid
flowchart LR
  Browser -->|"HTTP/SSE :8000"| App["app（FastAPI + 静态托管 web/dist）"]
  App --> MySQL[(MySQL 8)]
  App --> Redis[(Redis 7)]
  App -->|"DeepSeek API"| LLM[(LLM)]
  App -->|"本地 bge-m3 / FAISS"| Local[(进程内模型与索引)]
```

`docker-compose.yml` 起 MySQL + Redis + 应用；应用 `/ready` 作为容器 healthcheck。
`Dockerfile` 多阶段：`node:20` 构建前端 → Python 运行时并内置 bge-m3。
