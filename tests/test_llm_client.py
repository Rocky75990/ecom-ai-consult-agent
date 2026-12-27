# -*- coding: utf-8 -*-
"""LLM 公共客户端单测（llm_client.py）：重试/退避/不重试/响应解析（mock 传输层，不联网）。"""
import sys
import urllib.error
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import llm_client  # noqa: E402
from llm_client import LLMError, chat_completions, post_json  # noqa: E402


def _http_err(code):
    return urllib.error.HTTPError("http://x", code, "err", None, None)


def test_post_json_retries_retryable_http_error():
    calls = []

    def transport(url, payload, api_key, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise _http_err(503)
        return {"ok": True}

    orig = llm_client._http_post_json
    llm_client._http_post_json = transport
    try:
        out = post_json("http://x", {"a": 1}, "k", backoff=0, max_retries=2)
    finally:
        llm_client._http_post_json = orig
    assert out == {"ok": True}
    assert len(calls) == 2


def test_post_json_does_not_retry_400():
    calls = []

    def transport(url, payload, api_key, timeout):
        calls.append(1)
        raise _http_err(401)

    orig = llm_client._http_post_json
    llm_client._http_post_json = transport
    try:
        try:
            post_json("http://x", {}, "k", backoff=0, max_retries=2)
        except LLMError as e:
            assert "401" in str(e)
        else:
            raise AssertionError("401 应该直接抛 LLMError")
    finally:
        llm_client._http_post_json = orig
    assert len(calls) == 1  # 非可重试错误只请求一次


def test_post_json_retries_network_error_then_raises():
    calls = []

    def transport(url, payload, api_key, timeout):
        calls.append(1)
        raise urllib.error.URLError("connection refused")

    orig = llm_client._http_post_json
    llm_client._http_post_json = transport
    try:
        try:
            post_json("http://x", {}, "k", backoff=0, max_retries=2)
        except LLMError as e:
            assert "URLError" in str(e)
        else:
            raise AssertionError("重试耗尽应抛 LLMError")
    finally:
        llm_client._http_post_json = orig
    assert len(calls) == 3  # 1 次 + 2 次重试


def test_chat_completions_parses_content():
    def transport(url, payload, api_key, timeout):
        return {"choices": [{"message": {"content": "你好"}}]}

    orig = llm_client._http_post_json
    llm_client._http_post_json = transport
    try:
        out = chat_completions("http://x", "k", "m", [{"role": "user", "content": "hi"}])
    finally:
        llm_client._http_post_json = orig
    assert out == "你好"


def test_chat_completions_malformed_response():
    def transport(url, payload, api_key, timeout):
        return {"unexpected": True}

    orig = llm_client._http_post_json
    llm_client._http_post_json = transport
    try:
        try:
            chat_completions("http://x", "k", "m", [])
        except LLMError as e:
            assert "响应格式异常" in str(e)
        else:
            raise AssertionError("缺 choices 应抛 LLMError")
    finally:
        llm_client._http_post_json = orig


def test_chat_completions_payload_shape():
    captured = {}

    def transport(url, payload, api_key, timeout):
        captured.update(payload)
        return {"choices": [{"message": {"content": "ok"}}]}

    orig = llm_client._http_post_json
    llm_client._http_post_json = transport
    try:
        chat_completions("http://x", "k", "deepseek-chat",
                         [{"role": "user", "content": "hi"}], temperature=0.0, timeout=30)
    finally:
        llm_client._http_post_json = orig
    assert captured["model"] == "deepseek-chat"
    assert captured["temperature"] == 0.0
    assert captured["messages"] == [{"role": "user", "content": "hi"}]
