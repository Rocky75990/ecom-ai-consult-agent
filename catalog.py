# -*- coding: utf-8 -*-
"""商品目录匹配：把「T5 / HiTune T5 / 65W 充电器」等口语统一到目录商品。

商品目录是配置化的（config.json catalog），Agent / 路由 / 推荐共用这一层：
- 先按完整商品名与别名匹配（长词优先，避免 T5 被 T3 截断）；
- 再按品类匹配（支持「充电头」「拓展坞」等口语别名）；
- 同一品类多个商品时，用目录里排在最前面的商品作为默认款（如耳机默认 HiTune T3）。
"""
import re

CATEGORY_ALIASES = {
    "充电头": "充电器",
    "充电器": "充电器",
    "拓展坞": "扩展坞",
    "扩展坞": "扩展坞",
    "转接器": "扩展坞",
    "视频线": "数据线",
    "数据线": "数据线",
    "耳机": "耳机",
    "充电宝": "充电宝",
}


def _norm(text):
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", (text or "").lower())


def product_terms(item):
    """商品的可匹配词：完整名称优先，再加模型/系列别名。"""
    terms = [item.get("name", "")]
    terms += list(item.get("aliases", []) or [])
    return [t for t in dict.fromkeys(terms) if t]


def find_product(text, catalog):
    """返回 text 中提到的具体商品（最长匹配优先）。"""
    hay = _norm(text)
    best = None
    best_len = 0
    for item in catalog:
        for term in product_terms(item):
            needle = _norm(term)
            if needle and needle in hay and len(needle) > best_len:
                best = item
                best_len = len(needle)
    return best


def find_category(text):
    """从口语中识别品类（「充电头」→「充电器」）。

    商品提及出现得越早优先级越高，避免「充电宝自带数据线」被后半段的
    「数据线」误判成 HDMI 线；同位置再取更长词（「充电头」优先于「充电」）。
    """
    hay = _norm(text)
    hits = []
    for word, category in CATEGORY_ALIASES.items():
        needle = _norm(word)
        pos = hay.find(needle)
        if pos >= 0:
            hits.append((pos, -len(needle), category))
    if not hits:
        return None
    hits.sort()
    return hits[0][2]


def products_in_category(catalog, category):
    return [p for p in catalog if p.get("category") == category]


def default_product(catalog, category):
    """同品类默认商品：目录顺序第一个（T3 / P5 / 65W 充电器 ...）。"""
    items = products_in_category(catalog, category)
    return items[0] if items else None


def product_context(catalog, item):
    """商品对应的知识库 source 与 FAQ/说明书命中的判断依据。"""
    if not item:
        return {"source": None, "names": []}
    return {
        "source": item.get("source"),
        "names": [n for n in ([item.get("name")] + list(item.get("aliases", []) or [])) if n],
    }


def match_catalog(text, catalog):
    """一句话 -> 目录商品：具体商品名/别名优先，其次品类默认款。"""
    item = find_product(text, catalog)
    if item:
        return item
    category = find_category(text)
    return default_product(catalog, category) if category else None


def _strip_terms(text, terms):
    import re
    out = text
    for term in sorted({t for t in terms if t}, key=len, reverse=True):
        out = re.sub(re.escape(term), "", out, flags=re.IGNORECASE)
    return out.strip(" ，,。.？?！!、；;")


def strip_product_context(question, item):
    """去掉问题里的商品名/品类词，只保留属性词。

    商品上下文已由 metadata filter 注入；继续把商品名放进 BM25 query 会让
    高频商品词（扩展坞 / 65W / P5）盖过「多重 / 保修 / 发烫」等属性词。
    """
    if not item:
        return question
    terms = list(product_terms(item))
    category = item.get("category")
    terms += [word for word, cat in CATEGORY_ALIASES.items() if cat == category]
    terms += ["绿联", "UGREEN"]
    stripped = _strip_terms(question, terms)
    return stripped or question


def resolve_query(question, history, catalog):
    """指代消解 + 检索 query 构造（Agent 与检索评测共用）。

    返回 (query, item)。当前问题无商品时从历史找最近商品；有商品上下文时
    去掉商品名/品类词，配合调用方的元数据过滤，保留纯属性 query。
    """
    item = match_catalog(question, catalog)
    if item is None:
        for m in reversed(history or []):
            item = match_catalog(m.get("content", ""), catalog)
            if item:
                break
    if item is None:
        return question, None
    return strip_product_context(question, item), item


def source_matches_item(doc_source, item):
    """说明书类文档是否属于当前商品；常见通用文档不参与过滤。"""
    if not item:
        return True
    if doc_source in ("policy",):
        return True
    return doc_source == item.get("source")


def filter_docs_for_item(docs, item):
    """按当前商品过滤证据：该商品说明书 + 通用政策 + 该商品 FAQ。"""
    if not item:
        return docs
    names = [n for n in ([item.get("name")] + list(item.get("aliases", []) or [])) if n]
    out = []
    for d in docs:
        source = d.get("source", "")
        if source == "policy":
            out.append(d)
        elif source == "faq":
            content = d.get("content", "")
            if any(n and n in content for n in names):
                out.append(d)
        elif source == item.get("source"):
            out.append(d)
    return out
