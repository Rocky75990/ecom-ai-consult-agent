# -*- coding: utf-8 -*-
"""v5 服务化：FastAPI 把 ConsultAgent 包成 HTTP 服务。

接口：
  GET  /health        存活探针
  GET  /ready         就绪探针（kb + cache）
  POST /chat          问答（一次性返回，带 meta）
  POST /chat/stream   问答（SSE 流式输出）
  其余 /eval/* /kb/* /cases/* 见各模块

前端：web/（React + TypeScript + Vite），构建产物 web/dist 由本服务托管（SPA）。

安全：
  - 可选 API Key：设置环境变量 API_KEY 后，请求需带 X-API-Key；
  - 限流：滑动窗口，默认 60 次/分钟（环境变量 RATE_LIMIT_RPM）。
"""
import json
import os
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from env import load_env
load_env()

from agent import ConsultAgent  # noqa: E402
from ratelimit import RateLimiter  # noqa: E402
from eval.service import router as eval_router  # noqa: E402
from kb import KnowledgeBase  # noqa: E402
from health import readiness  # noqa: E402
from log_setup import setup_logging, get_logger  # noqa: E402
from cases_api import router as cases_router  # noqa: E402

setup_logging()
logger = get_logger("app")

ROOT = Path(__file__).resolve().parent
config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
agent = ConsultAgent(config)

# 中间件：config.mq.enabled 时 trace 走消息队列异步落库（sink 线程写存储）
if config.get("mq", {}).get("enabled"):
    from mq import start_trace_sink
    start_trace_sink(agent.mq, agent.store)

API_KEY = os.environ.get("API_KEY", "").strip()
RATE_LIMIT_RPM = int(os.environ.get("RATE_LIMIT_RPM", "60"))


limiter = RateLimiter(RATE_LIMIT_RPM)
app = FastAPI(title="电商商品咨询 Agent", version="v5")
app.include_router(eval_router, prefix="/eval")  # 测评中台接口
app.include_router(cases_router)                 # 评测集标注接口

# CORS：前端开发服务器（vite :5173）跨域调用；生产同源托管时可不生效
_origins = os.environ.get(
    "FRONTEND_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins if o.strip()],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """结构化访问日志：方法 / 路径 / 状态码 / 耗时（JSON 行）。"""
    t0 = time.time()
    response = await call_next(request)
    logger.info("http", extra={"extra_fields": {
        "method": request.method, "path": request.url.path,
        "status": response.status_code,
        "latency_ms": round((time.time() - t0) * 1000, 1),
    }})
    return response


class ChatRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    user_id: Optional[str] = None
    history: Optional[list] = None


def _check(request: Request):
    """鉴权（可选）+ 限流；返回限流 key。"""
    if API_KEY and request.headers.get("X-API-Key", "") != API_KEY:
        raise HTTPException(status_code=401, detail="invalid api key")
    key = request.headers.get("X-API-Key") or (
        request.client.host if request.client else "anonymous"
    )
    if not limiter.allow(key):
        raise HTTPException(status_code=429, detail="rate limit exceeded")
    return key


@app.get("/health")
def health():
    """存活探针：进程活着就 200（不查依赖）。"""
    return {
        "status": "ok",
        "embedding": agent.embedding.name,
        "reranker": agent.reranker.name,
        "cache": agent.cache.name,
    }


@app.get("/ready")
def ready():
    """就绪探针：知识库可读 + 缓存可用才 200，否则 503（供编排/负载均衡摘流）。"""
    result = readiness(agent)
    return JSONResponse(status_code=200 if result["ready"] else 503, content=result)


@app.post("/chat")
def chat(req: ChatRequest, request: Request):
    _check(request)
    collect = {}
    ans = agent.answer(
        req.question, history=req.history, session_id=req.session_id,
        user_id=req.user_id, _collect=collect,
    )
    return {"answer": ans, "meta": collect.get("meta", {})}


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, request: Request):
    _check(request)

    def gen():
        yield 'data: {"status": "thinking"}\n\n'
        collect = {}
        ans = agent.answer(
            req.question, history=req.history, session_id=req.session_id,
            user_id=req.user_id, _collect=collect,
        )
        meta = collect.get("meta", {})
        yield f"data: {json.dumps({'meta': meta}, ensure_ascii=False)}\n\n"
        step = 8
        for i in range(0, len(ans), step):
            delta = ans[i:i + step]
            yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/sessions/{session_id}/messages")
def session_messages(session_id: str, limit: int = 20):
    """会话历史（前端刷新后恢复对话用；来自缓存层）。"""
    msgs = agent.cache.get_messages(session_id, limit=max(1, min(limit, 100)))
    return {"session_id": session_id, "messages": msgs}


# ================================================================ 数据中台
class KBIngestRequest(BaseModel):
    """入库请求：服务器本地文档路径（txt/docx/pdf/md/html）。

    注：文件上传（multipart）需要 python-multipart 依赖，本机离线未装，
    中台场景按「服务器本地路径」入库；换有网环境可加 UploadFile 支持。
    """
    path: str
    source: Optional[str] = None
    chunk_size: int = 0
    overlap: int = 0


class KBRebuildRequest(BaseModel):
    chunk_size: int = 200
    overlap: int = 40


class KBChunkABRequest(BaseModel):
    configs: list = [
        {"name": "默认键值行", "chunk_size": 0, "overlap": 0},
        {"name": "200/40", "chunk_size": 200, "overlap": 40},
        {"name": "400/80", "chunk_size": 400, "overlap": 80},
    ]


def _kb_hotreload(stats):
    """向量热更新：只重嵌新增/变化的 chunk。"""
    changed = stats.get("added_ids", []) + stats.get("updated_ids", [])
    if changed:
        agent.retriever.reload(changed_ids=changed)
    return stats


@app.get("/kb/status")
def kb_status():
    return KnowledgeBase.wrap(agent.retriever.bm25).status()


@app.post("/kb/ingest")
def kb_ingest(req: KBIngestRequest):
    kb = KnowledgeBase.wrap(agent.retriever.bm25)
    try:
        stats = kb.ingest_path(req.path, source=req.source,
                               chunk_size=req.chunk_size, overlap=req.overlap)
    except (RuntimeError, FileNotFoundError, OSError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _kb_hotreload(stats)


@app.post("/kb/rebuild")
def kb_rebuild(req: KBRebuildRequest):
    kb = KnowledgeBase.wrap(agent.retriever.bm25)
    stats = kb.rebuild_from_config(chunk_size=req.chunk_size, overlap=req.overlap)
    return _kb_hotreload(stats)


@app.post("/kb/chunk-ab")
def kb_chunk_ab(req: KBChunkABRequest):
    try:
        return {"results": KnowledgeBase.chunk_ab(req.configs)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"{type(e).__name__}: {e}")


@app.get("/kb/search")
def kb_search(q: str, top_k: int = 10):
    """BM25 检索预览（标注页勾选 gold_docs 用）。"""
    docs = agent.retriever.bm25.search(q, top_k=max(1, min(top_k, 50)))
    return {"query": q, "docs": docs}


# ================================================================ 前端托管（React SPA）
FRONTEND_DIST = ROOT / "web" / "dist"
_ASSETS_DIR = FRONTEND_DIST / "assets"
if _ASSETS_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="assets")

_API_PREFIXES = ("chat", "health", "ready", "eval", "kb", "cases", "sessions",
                 "docs", "openapi.json", "redoc")


@app.get("/{full_path:path}", include_in_schema=False)
def serve_spa(full_path: str):
    """SPA history 路由兜底：未命中 API 的 GET 都回前端 index.html。"""
    head = full_path.split("/", 1)[0]
    if head in _API_PREFIXES:
        raise HTTPException(status_code=404, detail="not found")
    index = FRONTEND_DIST / "index.html"
    if not index.exists():
        raise HTTPException(status_code=404,
                            detail="前端未构建：cd web && npm install && npm run build")
    return FileResponse(index)
