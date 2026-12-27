# -*- coding: utf-8 -*-
"""结构化日志（log_setup.py）：标准库 logging + JSON formatter，无第三方依赖。

环境变量：
- LOG_LEVEL：日志级别（默认 INFO）
- LOG_JSON ：1=JSON 行（默认，便于采集/检索）；0=人类可读格式

用法：
    from log_setup import setup_logging, get_logger
    setup_logging()
    logger = get_logger("app")
    logger.info("http", extra={"extra_fields": {"path": "/chat", "status": 200}})
"""
import json
import logging
import os
import sys
import time


class JsonFormatter(logging.Formatter):
    """一行一条 JSON：ts/level/logger/msg + 业务字段（extra_fields）。"""

    def format(self, record):
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k, v in (getattr(record, "extra_fields", None) or {}).items():
            payload[k] = v
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level=None, json_format=None, force=False):
    """配置根 logger（幂等：重复调用不会重复加 handler）。"""
    root = logging.getLogger()
    env_level = os.environ.get("LOG_LEVEL", "INFO").upper()
    lvl = level or getattr(logging, env_level, logging.INFO)
    if json_format is None:
        json_format = os.environ.get("LOG_JSON", "1") not in ("0", "false", "False")
    if getattr(root, "_log_setup_done", False) and not force:
        root.setLevel(lvl)
        return root

    if force:
        root.handlers[:] = [h for h in root.handlers if not getattr(h, "_log_setup", False)]
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        JsonFormatter() if json_format
        else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    handler._log_setup = True
    root.addHandler(handler)
    root.setLevel(lvl)
    root._log_setup_done = True
    return root


def get_logger(name):
    return logging.getLogger(name)
