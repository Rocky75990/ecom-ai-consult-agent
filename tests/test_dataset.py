# -*- coding: utf-8 -*-
"""数据集 / 测评集质量门禁：规模、覆盖、gold 可追溯、多商品行为。"""
import contextlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ROOT = Path(__file__).resolve().parent.parent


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
    if store_path:
        cfg["store"]["path"] = store_path
    return cfg


def _cases():
    return json.loads((ROOT / "eval" / "cases.json").read_text(encoding="utf-8"))


def test_eval_set_scale_and_coverage():
    cases = _cases()
    assert len(cases) >= 250
    assert {c["intent"] for c in cases} == {"spec", "policy", "price", "complaint",
                                            "recommend", "unknown"}
    # 分层评测：单轮事实 / 口语改写 / 多轮 / 政策 / 价格 / 推荐 / 投诉 / 拒答 / 闲聊
    assert {c["slice"] for c in cases} >= {
        "spec", "paraphrase", "multi_turn", "policy", "price", "recommend",
        "complaint", "out_of_scope", "unknown",
    }
    assert sum(1 for c in cases if c.get("history")) >= 35
    assert sum(1 for c in cases if c["slice"] == "out_of_scope") >= 20
    products = {c["product"] for c in cases}
    assert len(products) >= 9  # 9 个 SKU + 通用/全部商品


def test_eval_cases_pass_data_quality_gate():
    from eval.dataset_stats import validate
    from db import load_corpus_chunks

    chunks = load_corpus_chunks()
    doc_ids = {f"{c['source']}:{c['title']}" for c in chunks}
    errors = validate(_cases(), doc_ids)
    assert errors == []
    # 扩容后的最小语料规模：9 个商品说明书 + FAQ + 政策
    assert len(chunks) >= 190
    assert len(doc_ids) == len(chunks)
    assert len({c["source"] for c in chunks}) >= 11


def test_corpus_has_multi_product_context_and_no_duplicate_ids():
    from db import load_corpus_chunks

    chunks = load_corpus_chunks()
    by_id = {f"{c['source']}:{c['title']}": c for c in chunks}
    assert by_id["manual_t5:蓝牙版本"]["content"].startswith("绿联 HiTune T5")
    assert "5.4" in by_id["manual_t5:蓝牙版本"]["content"]
    assert "不进入耳道" in by_id["manual_x6:佩戴方式"]["content"]
    assert "19.25Wh" in by_id["manual_p3:额定能量"]["content"]
    assert "100W" in by_id["manual_dock:供电"]["content"]
    # FAQ 也带商品前缀，防止 T5 的 App 能力被误当成 T3 的证据
    assert "HiTune T5" in by_id["faq:T5 App 功能"]["content"]
    assert "HiTune T3" in by_id["faq:充电口"]["content"]


def test_data_center_chunks_include_new_products():
    from kb import KnowledgeBase

    chunks = KnowledgeBase._data_chunks()
    sources = {c["source"] for c in chunks}
    assert {"manual", "powerbank", "manual_t5", "manual_x6", "manual_p3",
            "manual_gan65", "manual_gan100", "manual_dock", "manual_hdmi",
            "faq", "policy"} <= sources
    assert len(chunks) >= 190
    split = KnowledgeBase._data_chunks(chunk_size=200, overlap=40)
    ids = [f"{c['source']}:{c['title']}" for c in split]
    assert len(ids) == len(set(ids))


def test_catalog_matches_earliest_category_and_strips_context():
    from catalog import match_catalog, resolve_query

    catalog = _config()["catalog"]
    # 「充电宝自带数据线」里的「数据线」是属性，不是 HDMI 线 SKU
    assert match_catalog("充电宝自带数据线吗", catalog)["name"].endswith("P5 自带线充电宝 10000mAh")
    query, item = resolve_query("65W 充电器保修多久？", [], catalog)
    assert item["source"] == "manual_gan65"
    assert query == "保修多久"
    query, item = resolve_query("那它有多重？", [
        {"role": "user", "content": "HiTune T5 续航多久？"},
        {"role": "assistant", "content": "HiTune T5 单次约 8 小时。"},
    ], catalog)
    assert item["name"].startswith("绿联 HiTune T5")
    assert query == "那它有多重"


def test_recommend_matches_features_and_budget():
    from recommend import RecommendAgent

    rec = RecommendAgent(_config())
    assert "HiTune X6" in rec.run("推荐一款适合跑步的耳机")
    assert "HiTune T5" in rec.run("推荐一款 300 元以内的耳机")
    assert rec.run("推荐一款磁吸充电宝").find("P3") >= 0
    assert "65W" in rec.run("推荐一款 150 元以内的充电器")
    assert "暂无匹配" in rec.run("推荐一款 50 元以内的耳机")  # 预算内无货时给明确兜底
    # 无预算时按卖点排序，不被目录顺序带偏
    assert "HiTune X6" in rec.run("推荐一款支持防水的运动耳机")


def test_answer_gate_refuses_oos_and_cites_grounded_answer():
    from agent import ConsultAgent
    from db import BM25Retriever

    with tmpdir() as d:
        bm25 = BM25Retriever(db_path=d / "k.db")
        agent = ConsultAgent(_config(store_path=str(d / "s.db")), db=bm25, force_mock=True)
        try:
            refused = agent.answer("HiTune T3 能防水吗？", history=[])
            assert "无法回答" in refused and "来源" not in refused
            ok = agent.answer("HiTune T5 的蓝牙版本是多少？", history=[])
            assert "5.4" in ok and "来源" in ok
            # T3 不能同时连两台设备，而 T5 能；商品过滤后不能串证据
            no = agent.answer("HiTune T3 能同时连接两台设备吗？", history=[])
            assert "无法回答" in no
            yes = agent.answer("HiTune T5 能同时连接两台设备吗？", history=[])
            assert "两台设备" in yes and "来源" in yes
        finally:
            agent.store.close()
            bm25.close()


def test_metadata_filter_and_router_behaviour():
    from db import BM25Retriever
    from router import IntentRouter

    with tmpdir() as d:
        bm25 = BM25Retriever(db_path=d / "k.db")
        try:
            docs = bm25.search("蓝牙版本", top_k=5, allowed_sources={"manual_t5"})
            assert docs and all(doc["source"] == "manual_t5" for doc in docs)
        finally:
            bm25.close()

    router = IntentRouter(_config())
    assert router.route("退款多久到账？") == "policy"
    assert router.route("我要退款。") == "complaint"
    assert router.route("你们客服态度太差了。") == "complaint"
    assert router.route("今天北京天气怎么样？") == "unknown"
    assert router.route("推荐一款 300 元以内的耳机") == "recommend"
    assert router.route("P3 充电宝保修多久？") == "policy"
