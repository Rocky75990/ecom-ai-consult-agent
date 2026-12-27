# -*- coding: utf-8 -*-
"""标注接口（cases_api.py）：评测集 eval/cases.json 的读写，供前端标注页使用。

接口：
  GET  /cases              列出全部用例
  POST /cases              新增用例（自动生成 id）
  PUT  /cases/{case_id}    更新用例字段（gold_docs / 关键词 / 引用要求 / 意图 / 问题）
"""
import json
import threading
import time
from pathlib import Path
from typing import List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent
CASES_PATH = ROOT / "eval" / "cases.json"
_LOCK = threading.Lock()

router = APIRouter(prefix="/cases", tags=["cases"])


def _load():
    return json.loads(CASES_PATH.read_text(encoding="utf-8"))


def _save(cases):
    CASES_PATH.write_text(json.dumps(cases, ensure_ascii=False, indent=2), encoding="utf-8")


class CaseUpdate(BaseModel):
    gold_docs: Optional[List[str]] = None
    required_keywords: Optional[List[str]] = None
    forbidden_keywords: Optional[List[str]] = None
    expect_citation: Optional[bool] = None
    intent: Optional[str] = None
    question: Optional[str] = None


class CaseCreate(BaseModel):
    question: str
    intent: str = "spec"
    history: List[dict] = []
    gold_docs: List[str] = []
    required_keywords: List[str] = []
    forbidden_keywords: List[str] = []
    expect_citation: bool = True


@router.get("")
def list_cases():
    cases = _load()
    return {"total": len(cases), "cases": cases}


@router.post("")
def create_case(body: CaseCreate):
    with _LOCK:
        cases = _load()
        case = {"id": f"NEW-{int(time.time())}", **body.dict()}
        cases.append(case)
        _save(cases)
    return case


@router.put("/{case_id}")
def update_case(case_id: str, body: CaseUpdate):
    with _LOCK:
        cases = _load()
        for c in cases:
            if c.get("id") == case_id:
                for k, v in body.dict(exclude_unset=True).items():
                    c[k] = v
                _save(cases)
                return c
    raise HTTPException(status_code=404, detail=f"用例不存在: {case_id}")
