# -*- coding: utf-8 -*-
"""离线证据充分性门禁：防止「检索到一点沾边文档就硬答」。

生产环境有 LLM reranker 时，用 rerank 分数过滤即可；无 Key / 无模型时
reranker 会降级为 none，此时仍需一个不依赖大模型的兜底，否则「T3 能防水吗」
这类问题会拿「蓝牙版本」文档回显，Mock 生成阶段就会把无关内容当答案。

判定分两层（越保守越好，目标是宁可不答，也不编）：
1. 精确短语命中：问题中出现了证据的标题或同义词别名（如「发烫」-> 控温）；
2. 标题/别名 bigram 覆盖率达到阈值（兜底问法，如「蓝牙是什么版本」）。

只在 retrieving workflow 且 reranker 降级时生效；有真实 reranker 时不重复拦截。
"""
from catalog import CATEGORY_ALIASES, product_terms
from db import _bigrams, _norm

# 去掉与商品属性无关的口语/疑问词，避免有效问题因这些词拉低覆盖率。
STOP_PHRASES = (
    "多长时间", "什么", "怎么", "怎样", "哪些", "哪个", "多少", "多久",
    "请问", "麻烦", "帮我", "一下", "这个", "这款", "那款", "那个",
    "能不能", "能否", "可以吗", "啥样", "怎么样",
)
STOP_CHARS = set("的了吗呢呀啊吧是它那这请你我他她想要帮只把被给和与及在就都也还")

# 这些词即使命中也不足以证明「答到了具体问题」，不让它们单独构成精确命中。
GENERIC_PHRASES = {
    "充电", "电池", "连接", "功能", "支持", "时间", "参数", "规格", "产品",
    "设备", "手机", "使用", "模式", "可以", "需要", "电源", "商品", "情况",
    "耳机", "充电宝", "充电器", "扩展坞", "数据线",
}
MIN_COVERAGE = 0.6
# 这些通用词的 bigram 即使命中也不足以证明答到具体属性（如「无线」不应让
# 「支持无线充电吗」在只提到充电的文档上通过）。
GENERIC_BIGRAMS = set()
for _p in GENERIC_PHRASES:
    GENERIC_BIGRAMS.update(_bigrams(_p))
# 跨词边界的常见语法 bigram（「手机充电」/「耳机充电」都会产生「机充」），
# 不能拿它们证明「T3 能给手机充电」成立。
GENERIC_BIGRAMS.update({"机充", "能当", "当手", "当用", "持无", "线充"})


def attribute_terms(question, catalog):
    """去掉商品名/品类/疑问词后的问题属性 bigram 集合。"""
    text = (question or "").lower()
    removable = []
    for item in catalog:
        removable += product_terms(item)
    removable += list(CATEGORY_ALIASES.keys())
    for term in sorted(set(removable), key=len, reverse=True):
        if term:
            text = text.replace(term.lower(), "")
    for phrase in STOP_PHRASES:
        text = text.replace(phrase, "")
    text = _norm(text)
    text = "".join(ch for ch in text if ch not in STOP_CHARS)
    return set(_bigrams(text))


def _doc_phrases(doc):
    """证据可匹配短语：标题 + 同义词别名（按空格拆成短语）。"""
    phrases = [doc.get("title", "")]
    phrases += str(doc.get("aliases", "") or "").split()
    out = []
    for p in phrases:
        n = _norm(p)
        if len(n) >= 2 and n not in GENERIC_PHRASES:
            out.append(n)
    return out


def evidence_confidence(question, docs, catalog):
    """返回 0~1 的证据置信度：精确短语命中=1，否则取最高覆盖率。"""
    if not docs:
        return 0.0
    qn = _norm(question)
    for d in docs:
        for phrase in _doc_phrases(d):
            # \u8bcd\u7ec4\u8fde\u7eed\u547d\u4e2d\uff1a\u907f\u514d\u201c\u5145\u7535\u201d\u8fd9\u7c7b\u5927\u8bcd\u628a\u201c\u5145\u7535\u5b9d\u201d\u8bef\u5224\u4e3a\u5145\u7535\u5c5e\u6027\u3002
            if phrase in qn:
                return 1.0
    terms = attribute_terms(question, catalog)
    if not terms:
        return 0.0
    # 第二层：只要命中一个「非通用属性 bigram」即可（如「单只」「容量」），
    # 不要求覆盖率，避免「单只耳机多重」因口语虚词太多被误拒。
    specific = {t for t in terms if t not in GENERIC_BIGRAMS}
    for d in docs:
        text = _norm(d.get("title", "") + " " + str(d.get("aliases", "") or ""))
        if specific and any(t in text for t in specific):
            return 0.7
    # 第三层（兜底）：标题/别名 bigram 覆盖率。
    best = 0.0
    for d in docs:
        text = _norm(d.get("title", "") + " " + str(d.get("aliases", "") or ""))
        if not text:
            continue
        hit = sum(1 for t in terms if t in text)
        best = max(best, hit / len(terms))
    return round(best, 4)


def evidence_sufficient(question, docs, catalog, min_coverage=MIN_COVERAGE):
    """标题/同义词精确命中，或标题/别名覆盖率达标，才允许生成回答。"""
    return evidence_confidence(question, docs, catalog) >= min_coverage
