# -*- coding: utf-8 -*-
"""LLM 调用公共客户端（llm_client.py）：统一超时 / 重试 / 退避 / 异常语义。

改动前：llm.py / router.py / rerank.py / compress.py / eval/llm_judge.py 各自手写 urllib，
超时、重试、错误处理五花八门。抽成公共 client 后：

- 网络错误 / 超时 / 429 / 5xx → 指数退避 + 抖动重试（默认最多 2 次）
- 4xx（除 429 外）→ 不重试，直接抛 LLMError（鉴权/参数错重试也没用）
- 业务代码只需捕获 LLMError 一种异常
- 换厂商 / 改重试策略 / 加日志，只改这一处
"""
import json
import random
import time
import urllib.error
import urllib.request

RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """LLM 调用统一异常（网络失败 / 超时 / HTTP 错误 / 响应格式异常）。"""


def _http_post_json(url, payload, api_key, timeout):
    """单次 HTTP POST JSON（独立成函数，单测可替换传输层）。"""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _backoff_sleep(backoff, attempt):
    """指数退避 + 抖动；backoff<=0 时不等（测试用）。"""
    if backoff > 0:
        time.sleep(backoff * (2 ** attempt) + random.uniform(0, 0.2))


def post_json(url, payload, api_key, timeout=60, max_retries=2, backoff=0.5):
    """POST JSON 并返回解析后的 dict；按策略重试。"""
    for attempt in range(max_retries + 1):
        try:
            return _http_post_json(url, payload, api_key, timeout)
        except urllib.error.HTTPError as e:
            if e.code in RETRYABLE_STATUS and attempt < max_retries:
                _backoff_sleep(backoff, attempt)
                continue
            raise LLMError(f"HTTP {e.code}: {getattr(e, 'reason', '')}") from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            if attempt < max_retries:
                _backoff_sleep(backoff, attempt)
                continue
            raise LLMError(f"{type(e).__name__}: {e}") from e
        except (ValueError, json.JSONDecodeError) as e:  # 响应不是合法 JSON
            raise LLMError(f"响应解析失败：{e}") from e
    raise LLMError("重试耗尽")  # pragma: no cover


def chat_completions(url, api_key, model, messages, temperature=0.0, timeout=60,
                     max_retries=2, backoff=0.5):
    """OpenAI 兼容 /chat/completions，返回首条 choice 的 content。"""
    data = post_json(
        url,
        {"model": model, "messages": messages, "temperature": temperature},
        api_key, timeout=timeout, max_retries=max_retries, backoff=backoff,
    )
    try:
        return data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise LLMError(f"响应格式异常（缺 choices/message/content）：{e}") from e
