# -*- coding: utf-8 -*-
"""评测引擎端到端冒烟：run_full（embedding=none + mock + keyword 判官，不联网不加载模型）。

同时覆盖：ConsultAgent(force_mock=True) 构建（cli.py --mock 的回归测试）。
"""
import contextlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


@contextlib.contextmanager
def no_llm_key():
    """临时移除 LLM key：测试必须与真实 API 隔离（不花钱、不依赖网络）。"""
    saved = os.environ.pop("LLM_RERANK_API_KEY", None)
    try:
        yield
    finally:
        if saved is not None:
            os.environ["LLM_RERANK_API_KEY"] = saved


@contextlib.contextmanager
def tmpdir():
    d = Path(tempfile.mkdtemp())
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _config(store_path=None):
    cfg = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    cfg["embedding"]["provider"] = "none"
    cfg["rerank"]["provider"] = "none"
    cfg["cache"]["provider"] = "memory"
    cfg["store"]["provider"] = "sqlite"
    if store_path:
        cfg["store"]["path"] = store_path
    return cfg


def _cases(n=6):
    data = json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))
    return data[:n]


def test_consult_agent_force_mock():
    from agent import ConsultAgent
    with tmpdir() as d, no_llm_key():
        agent = ConsultAgent(_config(store_path=str(d / "s.db")), force_mock=True)
        try:
            assert agent.llm.model == "mock"
            assert agent.embedding.name == "none"
            ans = agent.answer("耳机续航多久")  # mock 回显证据，不抛异常
            assert isinstance(ans, str) and ans
        finally:
            agent.store.close()
            agent.retriever.bm25.close()


def test_run_full_keyword_judge():
    from eval.engine import run_full
    with tmpdir() as d, no_llm_key():
        result = run_full(_config(store_path=str(d / "s.db")), cases=_cases(6),
                          judge_mode="keyword", mock=True, save=True, results_dir=d)
        s = result["summary"]
        assert s["n_cases"] == 6
        assert result["retrieval"]["n_annotated"] >= 1
        assert 0.0 <= result["intent"]["accuracy"] <= 1.0
        saved = d / f"{result['run_id']}.json"
        assert saved.exists()
        loaded = json.loads(saved.read_text(encoding="utf-8"))
        assert loaded["run_id"] == result["run_id"]
        assert loaded["badcases"] == result["badcases"]


def test_run_full_llm_judge_unavailable_degrades():
    from eval.engine import run_full
    with tmpdir() as d, no_llm_key():
        result = run_full(_config(store_path=str(d / "s.db")), cases=_cases(3),
                          judge_mode="both", mock=True, save=False, results_dir=d)
        # 无 API Key → LLM 判官 unavailable，自动回退关键词单轨，评测不中断
        assert result["answer"]["llm"]["unavailable"] is True
        assert result["summary"]["answer_llm_rate"] is None
        assert result["summary"]["answer_overall_rate"] is not None
