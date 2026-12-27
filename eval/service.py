# -*- coding: utf-8 -*-
"""测评中台 · FastAPI 评测服务：把评测引擎包成 HTTP 接口。

接口（挂载到 app.py，前缀 /eval）：
  POST /eval/run            body: {"judge": "both|keyword|llm", "mock": false}
                            后台线程跑一轮评测，立即返回 run_id；
  GET  /eval/status        当前运行状态 + 本次进程内已跑的 run 列表；
  GET  /eval/runs          历史评测列表（只读 summary）；
  GET  /eval/report/{id}   某一轮完整结果（含 badcases / per_case，?detail=0 只给 summary）；
  GET  /eval/compare?a=&b= 两轮回归对比（指标 delta + 修复/退化）。

并发控制：同一时间只允许一轮评测在跑（线程 + 状态字典），避免重复压满 CPU/LLM。
"""
import json
import threading
import time
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from env import load_env
load_env()

from eval.engine import run_full, list_runs, load_run, compare_runs

ROOT = Path(__file__).resolve().parent.parent

router = APIRouter(tags=["eval"])


class RunRequest(BaseModel):
    judge: str = "both"
    mock: bool = False


class EvalService:
    """评测任务调度：后台线程 + 状态跟踪。"""

    def __init__(self, config):
        self.config = config
        self._lock = threading.Lock()
        self._jobs = {}  # run_id -> {"state", "summary"|"error"}

    def start(self, judge="both", mock=False):
        """启动一轮评测（后台线程）。已有任务在跑则拒绝。"""
        with self._lock:
            running = [k for k, v in self._jobs.items() if v.get("state") == "running"]
            if running:
                raise HTTPException(status_code=409, detail=f"已有评测在跑：{running[0]}")
            job_id = f"job-{int(time.time() * 1000)}"
            self._jobs[job_id] = {"state": "running", "judge": judge, "mock": mock}

        def _worker():
            try:
                result = run_full(self.config, judge_mode=judge, mock=mock, save=True)
                with self._lock:
                    self._jobs.pop(job_id, None)
                    self._jobs[result["run_id"]] = {"state": "done", "summary": result["summary"]}
            except Exception as e:  # 评测崩了也要可见，不能静默
                with self._lock:
                    self._jobs[job_id] = {"state": "error", "error": f"{type(e).__name__}: {e}"}

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        return job_id

    def status(self):
        with self._lock:
            return {"jobs": dict(self._jobs)}


_service = None


def get_service():
    global _service
    if _service is None:
        import os
        cfg_path = os.environ.get("EVAL_CONFIG", ROOT / "config.json")
        _service = EvalService(json.loads(Path(cfg_path).read_text(encoding="utf-8")))
    return _service


@router.post("/run")
def run(r: RunRequest):
    svc = get_service()
    return {"run_id": svc.start(judge=r.judge, mock=r.mock), "state": "started"}


@router.get("/status")
def status():
    return get_service().status()


@router.get("/runs")
def runs():
    return {"runs": list_runs()}


@router.get("/report/{run_id}")
def report(run_id: str, detail: int = Query(1, ge=0, le=1)):
    try:
        data = load_run(run_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"评测结果不存在: {run_id}")
    if not detail:
        return {"run_id": run_id, "summary": data.get("summary", {}),
                "badcases": data.get("badcases", [])}
    return data


@router.get("/compare")
def compare(a: str = Query(...), b: str = Query(...)):
    try:
        ra, rb = load_run(a), load_run(b)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    return compare_runs(ra, rb)


@router.get("/latest")
def latest():
    runs = list_runs()
    if not runs:
        raise HTTPException(status_code=404, detail="还没有任何评测存档")
    return load_run(runs[0]["run_id"])
