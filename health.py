# -*- coding: utf-8 -*-
"""健康检查（health.py）：/health 存活探针 vs /ready 就绪探针。

- /health：进程活着就 200（不依赖外部组件，用于 liveness）；
- /ready ：依赖就绪才 200（知识库可读 + 缓存可用），用于 readiness / 负载均衡摘流。
"""
import logging

logger = logging.getLogger("health")


def readiness(agent):
    """检查 Agent 依赖：知识库可读、缓存可读、LLM 配置状态。不抛异常，返回结构化结果。"""
    checks = {}
    ok = True

    try:
        kb = agent.retriever.bm25.kb_status()
        checks["kb"] = {"ok": True, "total": kb.get("total"),
                        "versions": [v.get("version") for v in kb.get("versions", [])]}
    except Exception as e:
        ok = False
        checks["kb"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    try:
        agent.cache.get_answer("__ready_probe__")  # 只读探测（不写入、不污染缓存）
        checks["cache"] = {"ok": True, "backend": getattr(agent.cache, "name", "?")}
    except Exception as e:
        ok = False
        checks["cache"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}

    model = getattr(getattr(agent, "llm", None), "model", "mock")
    checks["llm"] = {"ok": True, "mode": model, "configured": model != "mock"}

    return {"status": "ready" if ok else "not_ready", "ready": ok, "checks": checks}
