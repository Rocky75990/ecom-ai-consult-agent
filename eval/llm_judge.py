# -*- coding: utf-8 -*-
"""LLM-as-Judge 判官：按 rubric 给回答打 0~5 分（四维），与关键词判官双轨对照。

维度（每个 0~5 分）：
- accuracy     准确性：陈述与证据/事实一致，无编造数字或承诺；
- completeness 完整性：覆盖题目要求的关键信息（required_keywords）；
- relevance    相关性：直接回答用户问题；
- citation     引用合规：需要引用时是否标注 [来源]。

通过规则（映射关键词判官的三道检查 + 一道相关性）：
- accuracy >= 4
- relevance >= 3
- required_keywords 非空时 completeness >= 4
- expect_citation 为真时 citation >= 4

无 API Key / 调用失败时，judge() 返回 {"ok": False, "error": ...}，
引擎（engine.py）会自动回退到关键词判官单轨，并记录判官不可用原因。
这就是「双判官」的价值：LLM 判官没配好，评测链路仍可用、可解释。
"""
import json
import os
import re

from llm_client import chat_completions

RUBRIC = (
    "维度打分标准（0~5 整数）：\n"
    "- accuracy 准确性：答案陈述是否与证据/事实一致、有无编造数字或承诺；0=大量编造，5=完全准确无编造\n"
    "- completeness 完整性：是否覆盖「要求关键信息」里的所有要点；无要求时记 5\n"
    "- relevance 相关性：是否直接回答了用户问题；0=答非所问，5=完全切题\n"
    "- citation 引用合规：需要引用来源时是否标注了 [来源: xxx]；不需要引用时记 5\n"
)

# 通过阈值
GATE_ACCURACY = 4
GATE_RELEVANCE = 3
GATE_COMPLETENESS = 4
GATE_CITATION = 4


def _extract_json(text):
    """稳健地抠出 JSON；失败返回空 dict（与 router/rerank 同一套实现）。"""
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        try:
            return json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            pass
    return {}


def _call_api(url, api_key, model, prompt, timeout=60):
    """默认 HTTP 传输层（可用 monkeypatch 替换做单测）→ 走公共 client（重试/退避）。"""
    return chat_completions(url, api_key, model, [{"role": "user", "content": prompt}],
                            temperature=0.0, timeout=timeout)


class LLMJudge:
    """LLM 判官。available=False 时引擎跳过并回退关键词判官。"""

    def __init__(self, url, api_key, model="deepseek-chat", timeout=60):
        self.url = url
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.name = f"llm-judge:{model}"
        self._call_api = _call_api  # 实例属性，单测可替换

    @classmethod
    def from_config(cls, config):
        """从 config（与 rerank 共用 DeepSeek 判官配置）+ 环境变量构建。"""
        rcfg = config.get("rerank", {})
        key = os.environ.get("LLM_RERANK_API_KEY", rcfg.get("api_key", "")).strip()
        url = rcfg.get("url", "")
        model = rcfg.get("model", "deepseek-chat")
        if key and url:
            return cls(url, key, model)
        return UnavailableJudge("missing key/url")

    @property
    def available(self):
        return bool(self.url and self.api_key)

    def _build_prompt(self, case, question, answer, evidence=""):
        req_kw = case.get("required_keywords", []) or []
        expect_cite = case.get("expect_citation", True)
        evidence = (evidence or "").strip()
        ev = evidence[:1500] if evidence else "（无检索证据）"
        return (
            "你是评测判官。给定「用户问题、检索证据、助手回答」，按 rubric 对回答打 0~5 分。\n\n"
            + RUBRIC
            + f"\n本题信息：\n- 意图：{case.get('intent', 'unknown')}\n"
            + f"- 要求关键信息：{req_kw if req_kw else '（无硬性要求）'}\n"
            + f"- 是否需要引用来源：{'是' if expect_cite else '否'}\n\n"
            + f"用户问题：{question}\n\n检索证据：\n{ev}\n\n助手回答：{answer}\n\n"
            + "只输出一个 JSON 对象，不要输出其它内容：\n"
            + '{"accuracy": 5, "completeness": 5, "relevance": 5, "citation": 5, "reason": "一句话理由"}'
        )

    @staticmethod
    def _parse(text):
        d = _extract_json(text)
        scores = {}
        for dim in ("accuracy", "completeness", "relevance", "citation"):
            try:
                scores[dim] = max(0, min(5, int(round(float(d.get(dim, 0))))))
            except (KeyError, TypeError, ValueError):
                scores[dim] = 0
        return scores, str(d.get("reason", ""))[:300]

    @staticmethod
    def _pass(scores, case):
        """按阈值 + 题目要求判定通过与否。"""
        if scores.get("accuracy", 0) < GATE_ACCURACY:
            return False
        if scores.get("relevance", 0) < GATE_RELEVANCE:
            return False
        if case.get("required_keywords") and scores.get("completeness", 0) < GATE_COMPLETENESS:
            return False
        if case.get("expect_citation", True) and scores.get("citation", 0) < GATE_CITATION:
            return False
        return True

    def judge(self, case, question, answer, evidence=""):
        """返回 {"ok", "passed", "scores", "reason"}；调用失败返回 {"ok": False, "error"}。"""
        if not self.available:
            return {"ok": False, "error": "judge unavailable (missing key/url)"}
        try:
            content = self._call_api(
                self.url, self.api_key, self.model,
                self._build_prompt(case, question, answer, evidence), self.timeout,
            )
            scores, reason = self._parse(content)
            return {
                "ok": True, "passed": self._pass(scores, case),
                "scores": scores, "reason": reason,
            }
        except Exception as e:  # 网络/超时/格式错误：判官降级而非让整个评测中断
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}


class UnavailableJudge(LLMJudge):
    """未配置 API Key 时的占位判官：available=False，judge 恒返回不可用。"""

    def __init__(self, reason):
        super().__init__("", "", "")
        self.reason = reason
        self.name = "llm-judge:unavailable"

    @property
    def available(self):
        return False

    def judge(self, case, question, answer, evidence=""):
        return {"ok": False, "error": self.reason}
