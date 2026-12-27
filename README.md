# 电商 AI 咨询平台（RAG + 多 Agent + 评测中台）

一个面向「绿联 HiTune T3 蓝牙耳机 / P5 充电宝」的商品咨询系统：**意图路由 → BM25 + 向量混合检索 → LLM 重排 → 证据式回答**（无据拒答），并配套**测评中台**、**数据中台**与可替换的**中间件抽象**。无 API Key / 无模型时自动降级为纯检索 + Mock，离线也能完整跑通。

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.128-009688)
![React](https://img.shields.io/badge/React-18-61dafb)
![TypeScript](https://img.shields.io/badge/TypeScript-5.6-3178c6)
![LangGraph](https://img.shields.io/badge/LangGraph-0.6-ff6b6b)
![License](https://img.shields.io/badge/License-MIT-green)

## 亮点（给面试官）

- **手写检索链路**：中文 bigram 手写 BM25（k1/b/IDF + 标题与整串加分）∪ bge-m3 向量（FAISS），RRF 融合，并集候选交 LLM 判官重排（阈值过滤）。
- **双判官评测中台**：关键词判官 + LLM 四维 rubric 判官（准确性/完整性/相关性/引用合规），badcase 归档、指标趋势、两轮回归对比（修复/退化/仍失败）。
- **112 条评测用例**（89 条带 gold_docs）：`recall@5=0.893`、`MRR=0.772`、意图 `112/112`、回答双判官 `112/112`（保留完整迭代记录：91.1% → 97.3% → 100%）。
- **数据中台**：版本化知识库增量入库（`doc_id + content_hash` 幂等）、切片参数 A/B、纯标准库 PDF/docx 解析、标注闭环（回写 `eval/cases.json`）。
- **中间件抽象 + 优雅降级**：MQ（memory/Kafka）、VectorStore（FAISS/Milvus）、Tracer（noop/Langfuse）、Store（SQLite/MySQL）、Cache（Redis/fakeredis/内存）；LLM 公共 client 统一超时/重试/退避。
- **工程化**：132 项单测、GitHub Actions（前端构建 + pytest + 评测门禁）、Docker 多阶段构建、compose 起 MySQL+Redis+应用、结构化 JSON 日志、`/ready` 就绪探针、API Key + 滑动窗口限流。
- **前端**：React 18 + TypeScript + Vite + React Router，SSE 流式对话、评测看板、知识库管理、标注页面。

## 系统架构

```mermaid
flowchart LR
  subgraph FE["前端 web/ React+TS+Vite"]
    A1[对话 / 评测看板 / 知识库 / 标注]
  end
  FE --> API["FastAPI（鉴权 / 限流 / 日志 / SPA 托管）"]
  API --> AGENT["ConsultAgent<br/>意图路由 → Skill → Workflow"]
  AGENT --> RET["混合检索<br/>BM25 ∪ FAISS(bge-m3) → RRF"]
  RET --> RR["LLM 重排<br/>0~1 相关性打分 + 阈值过滤"]
  RR --> GEN["LLM 生成 / Mock 回显"]
  AGENT --> STORE[(SQLite / MySQL<br/>messages · profile · traces)]
  AGENT --> CACHE[(L1 LRU + Redis)]
  AGENT --> MQ[(memory / Kafka)]
  API --> EVAL["测评中台<br/>双判官 · 存档 · 回归 · 看板"]
  API --> KB["数据中台<br/>版本化入库 · 切片 A/B · 标注"]
  HARNESS["LangGraph Harness<br/>多 Agent 调度 / checkpoint / 热插拔"] -.-> AGENT
```

更详细的模块图、请求生命周期与部署拓扑见 [docs/architecture.md](docs/architecture.md)。

## 快速开始

要求：Python 3.9+；Node 18+（仅 Web 前端需要）；可选 DeepSeek API Key（不配也能跑）。

```bash
# 1) 安装后端依赖
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# 2)（可选）配置真实 LLM：不配则自动走 MockLLM + 纯 BM25
cp .env.example .env      # 填写 LLM_RERANK_API_KEY（DeepSeek）

# 3) 运行测试（132 项）
python tests/run_tests.py          # 或用 pytest：pytest tests -q

# 4) 离线基线评测（无需 key）
python eval/run.py --judge keyword --mock

# 5) 交互式 CLI
python cli.py --mock

# 6) Web（React 前端 + FastAPI）
cd web && npm install && npm run build && cd ..
uvicorn app:app --host 0.0.0.0 --port 8000     # http://localhost:8000
```

Docker 一键起 MySQL + Redis + 应用：

```bash
docker compose up --build
```

> 首次构建会把 bge-m3 模型打进镜像（约 3GB）；本地无模型缓存时会自动降级为纯 BM25 并打印警告。

## 核心接口

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/chat` | 问答，返回 `{answer, meta{intent, skill, product, latency_ms}}` |
| POST | `/chat/stream` | SSE 流式（`thinking` → `meta` → `delta` → `[DONE]`） |
| GET | `/sessions/{id}/messages` | 会话历史（缓存层） |
| GET | `/health` `/ready` | 存活探针 / 就绪探针（kb + 缓存） |
| POST | `/eval/run` | 后台跑一轮评测 |
| GET | `/eval/runs` `/eval/report/{id}` `/eval/compare?a=&b=` `/eval/status` | 评测结果 / 报告 / 回归对比 / 任务状态 |
| GET | `/kb/status` | 知识库总量 / 版本 / 来源 |
| POST | `/kb/ingest` `/kb/rebuild` `/kb/chunk-ab` | 入库 / 重切 / 切片 A/B |
| GET | `/kb/search?q=` | BM25 检索预览（标注页用） |
| GET/POST/PUT | `/cases` `/cases/{id}` | 评测集读取 / 新增 / 更新（标注页用） |

FastAPI 交互式文档：启动后访问 `/docs`。

## 评测结果（2026-12-27，真实 DeepSeek + 本地 bge-m3）

| 指标 | 结果 |
|---|---|
| 检索 recall@5（89 条带标注） | **0.893** |
| 检索 MRR | **0.772** |
| 意图路由准确率（112 条） | **112/112 = 100%** |
| 回答 · 关键词判官 | **112/112 = 100%** |
| 回答 · LLM 判官 | **112/112 = 100%** |
| 双判官一致性 | **100%** |

生成端使用 Mock（回答 = 证据回显），衡量的是「检索 + 路由 + 证据式回答」基线；判官为真实 DeepSeek API。
迭代故事：首轮 LLM 判官 91.1%（10 badcase，判官看不到检索证据导致引用误判）→ 证据透传后 97.3%（剩推荐类引用来源问题）→
统一「商品目录」证据后 100%，`--compare` 显示修复 3、退化 0。详见 [docs/evaluation.md](docs/evaluation.md)。

> **口径说明（v5.4 起）**：评测集已从 112 条扩至 **257 条**（新增 8 篇商品手册，配套 `catalog.py` 商品目录统一与 `evidence.py` 证据充分性门禁）。
> 上表为 v5.3 的 112 条正式评测（真实 DeepSeek 判官 + 本地 bge-m3）。
> v5.4 离线基线（mock 生成端 + 关键词判官，无 key 可复现）最新存档：`docs/evals/eval-run-20261227-214741.json`（257 条，recall@k=1.0、MRR=0.966、意图/回答 100%）；
> 257 条的 LLM 判官正式结果待补跑（需 DeepSeek key）。

## 技术栈

| 层 | 技术 |
|---|---|
| 语言/包管理 | Python 3.9+，`requirements.txt` / `pyproject.toml`（可用 uv） |
| LLM | DeepSeek（OpenAI 兼容 API）；`llm_client.py` 统一超时/重试/退避；无 key 时 MockLLM |
| Embedding | 本地 `BAAI/bge-m3`（sentence-transformers）；可选 API（SiliconFlow） |
| 检索 | 手写 BM25（中文 bigram）+ FAISS `IndexFlatIP`；可选 Milvus |
| 重排 | LLM-as-Judge 相关性打分；可选 bge-reranker API |
| 编排 | 自研迷你状态机（consult）+ LangGraph `StateGraph`（多 Agent / checkpoint / 热插拔） |
| 服务 | FastAPI + Uvicorn；API Key、滑动窗口限流、SSE、CORS、JSON 结构化日志 |
| 存储/缓存 | Redis（fakeredis 降级）+ L1 LRU；SQLite 默认 / MySQL（pymysql）可切换 |
| 消息队列 | 内存线程队列（默认）/ Kafka（confluent-kafka 可选），用于 trace 异步落库 |
| 前端 | React 18 + TypeScript + Vite + React Router；FastAPI 同源托管 SPA |
| 部署 | Docker 多阶段构建 + docker-compose（MySQL + Redis + 应用） |
| 测试/CI | 132 项单测（pytest 兼容 + 无依赖 runner）、GitHub Actions（前端构建 + pytest + 评测门禁） |

## 目录结构

```
.
├── agent.py                # ConsultAgent：工作流/记忆/观测/缓存/MQ/追踪
├── app.py                  # FastAPI 入口 + 前端托管
├── router.py               # 意图路由（规则 → LLM 语义兜底）
├── db.py / hybrid.py       # BM25 知识库 / 混合检索（RRF、并集召回）
├── embedding.py / rerank.py / vectorstore.py  # 向量、重排、向量库抽象
├── llm.py / llm_client.py  # 生成、公共 LLM client（重试/超时/退避）
├── compress.py / memory.py / cache.py          # 上下文压缩、会话/画像存储、缓存
├── harness.py / workflow.py / skills.py / recommend.py  # 多 Agent 调度、状态机、Skill、导购
├── mq.py / observe.py / health.py / log_setup.py / ratelimit.py / factory.py
├── ingest.py / kb.py / cases_api.py           # 数据中台、标注 API
├── eval/                   # 测评中台：引擎、判官、CLI、服务、用例、脚本
├── demos/                  # 可运行演示：多 Agent、记忆、压缩、MQ 异步 trace
├── tests/                  # 132 项单测（含无依赖 runner）
├── data/                   # 知识库数据（说明书、FAQ、政策、同义词）
├── web/                    # React + TS 前端（src/pages, src/api.ts, styles.css）
├── docs/                   # 架构 / 设计决策 / 评测
├── .github/workflows/ci.yml
├── Dockerfile / docker-compose.yml / Makefile
└── config.json / .env.example / pyproject.toml / requirements.txt
```

## 工程化实践

- **配置驱动 + 工厂**：`factory.py` 注册 embedding / rerank / cache / store / mq / tracer，换实现只改配置；所有可选组件缺依赖时优雅降级。
- **可观测性**：每条 trace 记录意图/skill/商品/耗时/token/成本；可经 MQ 异步落库；JSON 结构化日志 + HTTP 访问日志；`/ready` 就绪探针。
- **可靠性**：LLM client 重试/退避（429/5xx/网络），4xx 不重试；缓存 TTL 与限流器过期清理；知识库版本化 + 缓存按 KB 指纹失效。
- **评测门禁**：CI 跑前端构建 + 132 项单测 + 离线评测（`EVAL_MIN_INTENT_RATE` / `EVAL_MIN_ANSWER_RATE` / `EVAL_MIN_RECALL` 可配）。
- **数据治理**：知识块版本/来源可追溯；切片参数化 + A/B；同义词表；标注回写评测集。
- **部署**：多阶段 Docker（Node 构建前端 + Python 运行时内置 bge-m3）、compose（MySQL + Redis + 应用 + 健康检查 + 数据卷）。

## 项目演进

| 版本 | 内容 |
|---|---|
| v1 | 词袋/二元组检索 + 简单加权 |
| v2 | 手写 BM25 + 规则路由 + 评测用例 |
| v3 | 混合检索（BM25 ∪ 向量）+ LLM 重排 + LLM 语义路由 |
| v4 | 记忆工程：指代消解、跨会话画像、分层上下文压缩、trace 观测、SQLite 持久化 |
| v5 | 服务化 FastAPI + Redis 分层缓存 + FAISS + LangGraph 多 Agent + Docker |
| v5.1+ | 测评中台（双判官/存档/回归/看板）、数据中台（入库/版本/切片 A/B/标注）、中间件抽象（MQ/VectorStore/Langfuse）、LLM 公共 client、结构化日志、`/ready` |
| v5.4 | React + TypeScript + Vite 前端替换 Streamlit（对话/看板/知识库/标注），SPA 同源托管 |
| v5.5 | 评测集扩至 257 条（新增 8 篇商品手册）、商品目录统一（`catalog.py`）、证据充分性门禁（`evidence.py`）、数据集体检（`eval/dataset_stats.py`） |

## 文档

- [架构说明](docs/architecture.md) — 模块图、请求生命周期、检索链路、编排、评测/数据中台、部署拓扑
- [设计决策与取舍](docs/design-decisions.md) — 为什么手写 BM25/RRF/LLM 判官，为什么缓存 key 含画像与 KB 指纹，中间件降级哲学
- [评测方法与结果](docs/evaluation.md) — 评测集、双判官 rubric、迭代记录、复现命令

## 已知限制与后续

- 语料规模小（47 chunk），10 条召回不全用例仍存在（型号/品牌等），后续可用同义词扩充、查询改写、产品域元数据过滤。
- SSE 为「生成完成后分块推送」，未做 token 级真流式；无前端 e2e 测试。
- Kafka / Milvus / Langfuse 为可选实现（接口 + 降级路径已测试），未在真实集群验证。
- 鉴权为共享 API Key，无用户体系/配额持久化；存储未接连接池与迁移工具。
- 评测默认 mock 生成（衡量检索基线）；有 key 时可关闭 mock 测真实生成质量。

## 仓库说明

> 本仓库为作品集整理后统一上传（提交历史为整理记录，非开发全程历史）；版本演进见上方「项目演进」与 `docs/`。

## License

[MIT](LICENSE)
