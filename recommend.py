# -*- coding: utf-8 -*-
"""推荐/导购 Agent：基于商品目录 + 用户画像做推荐（v5 多 Agent 之一）。"""
import re

from catalog import find_category, find_product

# 「有几款 / 有哪些」这类列表/数量类问题，不返回单个推荐，而是返回该品类的全部商品
LIST_KW = ("几款", "几件", "几个", "哪些", "都有", "都有什么", "列表", "清单", "现在有", "多少款")

# 用户口语 -> 商品目录 tags / 名称里的卖点词；命中越多越靠前。
FEATURE_SYNONYMS = {
    "跑步": "运动", "健身": "运动", "运动": "运动",
    "出汗": "防水", "防水": "防水", "游泳": "防水",
    "安静": "降噪", "噪音": "降噪", "降噪": "降噪",
    "无损": "LDAC", "音质": "LDAC", "ldac": "LDAC",
    "无线充": "磁吸", "磁吸": "磁吸",
    "电脑": "笔记本", "笔记本": "笔记本",
    "显示器": "4K", "多屏": "4K",
    "高清": "8K", "上飞机": "飞机", "飞机": "飞机",
    "长续航": "续航", "续航": "续航", "快充": "快充",
    "65w": "65W", "100w": "100W", "大容量": "mAh",
}


def _feature_score(question, item):
    hay = (item.get("name", "") + " " + " ".join(item.get("tags", []))).lower()
    q = (question or "").lower()
    score = 0
    for word, feature in FEATURE_SYNONYMS.items():
        if word in q and feature.lower() in hay:
            score += 1
    return score


def _cheap_sort(question):
    return any(k in (question or "") for k in ("便宜", "性价比", "实惠", "最省"))


def _budget_from_question(question):
    """显式预算：预算 300 / 300 以内 / 300 以下 / 不超过 300。"""
    m = re.search(r"(?:预算|不超过|低于|最多|价格在?|控制在?)\s*(\d+)", question)
    if not m:
        m = re.search(r"(\d+)\s*(?:元|块)?\s*(?:以内|以下|左右)", question)
    return int(m.group(1)) if m else None


class RecommendAgent:
    name = "recommend"

    def __init__(self, config):
        self.catalog = config.get("catalog", [])

    def run(self, question, history=None, profile=None):
        profile = profile or {}
        # 1) 判断品类：直接支持目录品类与「充电头 / 拓展坞」等口语别名
        category = find_category(question)
        picks = [p for p in self.catalog if category is None or p["category"] == category]
        if not picks:
            return "抱歉，暂时没有匹配的商品可以推荐。"

        # 1.2) 明确点名商品时优先推荐它（如「推荐一下 T5」）
        named = find_product(question, self.catalog)
        if named is not None:
            picks = [named]

        # 1.5) 列表/数量类问题 → 返回该品类的全部商品（不挑单个推荐）
        if any(k in question for k in LIST_KW):
            names = "、".join(p["name"] for p in picks)
            return f"- [来源: 商品目录] 目前共有 {len(picks)} 款{category or '商品'}：{names}"

        # 2) 预算过滤：问题里的显式预算优先，其次复用跨会话画像
        budget = profile.get("预算", "")
        cap = _budget_from_question(question)
        if cap is None and budget:
            m = re.search(r"(\d+)", budget)
            if m:
                cap = int(m.group(1))
        if cap is not None:
            within = [p for p in picks if p["price"] <= cap]
            if not within:
                return (f"- [来源: 商品目录] 抱歉，预算 {cap} 元内暂无匹配的"
                        f"{category or '商品'}，可以适当提高预算或换一个品类。")
            picks = within
            # 预算内先匹配卖点，再优先推荐价格更接近预算上限的款式。
            if any(_feature_score(question, p) for p in picks):
                picks = sorted(picks, key=lambda p: (-_feature_score(question, p), -p["price"]))
            else:
                picks = sorted(picks, key=lambda p: -p["price"])
        elif _cheap_sort(question):
            picks = sorted(picks, key=lambda p: p["price"])
        else:
            # 先按卖点匹配度排序（运动->X6、LDAC->T5、磁吸->P3），同分保持目录顺序。
            picks = sorted(picks, key=lambda p: -_feature_score(question, p))

        best = picks[0]
        tags = "、".join(best.get("tags", []))
        note = f"，在您的预算 {cap} 元内" if cap is not None else ""
        return f"- [来源: 商品目录] 推荐：{best['name']}（参考价 {best['price']} 元{note}），特点：{tags}"
