# -*- coding: utf-8 -*-
"""结构化日志单测（log_setup.py）：JSON 格式 / 业务字段 / 幂等配置。"""
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from log_setup import JsonFormatter, get_logger, setup_logging  # noqa: E402


def test_json_formatter_includes_extra_fields():
    rec = logging.LogRecord(
        name="app", level=logging.INFO, pathname=__file__, lineno=1,
        msg="http", args=(), exc_info=None,
    )
    rec.extra_fields = {"path": "/chat", "status": 200}
    line = JsonFormatter().format(rec)
    data = json.loads(line)
    assert data["msg"] == "http"
    assert data["level"] == "INFO"
    assert data["path"] == "/chat" and data["status"] == 200


def test_json_formatter_handles_exception():
    try:
        1 / 0
    except ZeroDivisionError:
        import sys as _sys
        exc = _sys.exc_info()
    rec = logging.LogRecord(
        name="app", level=logging.ERROR, pathname=__file__, lineno=1,
        msg="boom", args=(), exc_info=exc,
    )
    data = json.loads(JsonFormatter().format(rec))
    assert "ZeroDivisionError" in data["exc"]


def test_setup_logging_idempotent():
    root = logging.getLogger()
    orig_handlers = list(root.handlers)
    orig_level = root.level
    try:
        setup_logging(level=logging.DEBUG, force=True)
        n1 = len([h for h in root.handlers if getattr(h, "_log_setup", False)])
        setup_logging(level=logging.DEBUG)
        n2 = len([h for h in root.handlers if getattr(h, "_log_setup", False)])
        assert n1 == 1 and n2 == 1  # 重复调用不重复加 handler
    finally:
        root.handlers[:] = orig_handlers
        root.level = orig_level


def test_get_logger_name():
    assert get_logger("x").name == "x"
