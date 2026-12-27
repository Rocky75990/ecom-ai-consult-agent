# 评测方法与结果

> 注：本页记录的是 v5.3 的 **112 条**正式评测；v5.4 起评测集已扩至 257 条，最新离线存档见 `docs/evals/`（口径说明见 README「评测结果」段）。

## 1. 评测集

- `eval/cases.json`：**112 条**用例，覆盖 spec / policy / price / complaint / recommend / unknown 六类意图；
  其中 **89 条**带 `gold_docs` 标注（用于检索评测）。
- 标注闭环：前端「标注」页检索 top-10 勾选 `gold_docs`（或通过 `PUT /cases/{id}`），
  形成「标注 → 评测 → badcase → 再标注」。

## 2. 三个评测对象（分开评，互不混淆）

| 对象 | 指标 | 实现 |
|---|---|---|
| 检索 | recall@5 / precision@5 / MRR（仅带 gold 用例） | `eval/retriever_eval.py` |
| 意图路由 | 准确率 | `eval/engine.py::evaluate_intent` |
| 回答质量 | 关键词 / 禁止词 / 引用三检查（关键词判官）+ LLM 四维 rubric（LLM 判官） | `eval/judge.py`、`eval/llm_judge.py` |

LLM 判官四维（0~5 分）：准确性、完整性、相关性、引用合规；通过阈值：
准确性≥4、相关性≥3、有要求关键词时完整性≥4、需引用时引用≥4。

## 3. 最新结果（2026-12-27，真实 DeepSeek + 本地 bge-m3）

```
向量检索：local:BAAI/bge-m3 | rerank：llm-rerank:deepseek-chat | cache: layered(redis)
检索评测（89 条带标注用例，top_k=5）：
  recall@5    = 0.893
  precision@5 = 0.213
  MRR         = 0.772
意图路由准确率：112/112 = 100.0%
回答评测：112 条用例
  关键词判官：112/112 = 100.0%
  LLM 判官   ：112/112 = 100.0%
  双判官一致性：100.0%
```

> 说明：生成端使用 `--mock`（回答 = 证据回显），因此这轮评测衡量的是「检索 + 路由 + 证据式回答」的基线质量；
> 判官为真实 DeepSeek API。开启真实生成（不 mock）时，同一框架可直接重跑。

## 4. 评测驱动的迭代记录（badcase 修复故事）

| 轮次 | 改动 | 结果变化 |
|---|---|---|
| 第 1 轮 | 双判官首跑 | LLM 判官 102/112 = 91.1%，10 个 badcase |
| 第 2 轮 | **判官透传检索证据**（引用可核对） | LLM 判官 109/112 = 97.3%，剩 3 个推荐类 badcase |
| 第 3 轮 | **推荐类证据统一为「商品目录」**（引用来源对齐）+ P0 修复（价格按商品 / 缓存键含画像与 KB 版本等） | **112/112 = 100%**，`--compare`：修复 3、退化 0 |
| 第 4 轮 | LLM 公共 client（超时/重试/退避）重构 | 5 条真实冒烟用例 5/5 通过 |

回归对比输出（第 2 轮 → 第 3 轮）：

```
回答(LLM判官)  0.9732 -> 1.0  (+0.0268)
badcase 数     3 -> 0
修复：['RC-001', 'RC-002', 'RC-003']
退化：无
```

## 5. 复现

```bash
# 离线基线（无需任何 key / 模型，CI 同款）
EMBEDDING_PROVIDER=none RERANK_PROVIDER=none python eval/run.py --judge keyword --mock --ci

# 全量双判官（需 .env 配置 DeepSeek key；本地有 bge-m3 缓存）
python eval/run.py --judge both --mock

# 查看历史 / 回归对比
python eval/run.py --list
python eval/run.py --compare <RUN_A> <RUN_B>
```

结果存档于 `eval/results/runs/{run_id}.json`（含 `summary` / `badcases` / `per_case` / 知识库版本），
`eval/results/latest.json` 为最近一轮。前端「评测看板」页（`/dashboard`）可视化趋势与对比。

## 6. 检索召回不全的 badcase（当前仍存在，待优化）

10 条 recall 不全主要集中在：型号、品牌、单元、接口、智能管理等（如「这款耳机的型号是什么？」召回不到 `manual:型号`）。
改进方向：同义词表扩充（已有 `data/synonyms.json` 机制）、查询改写、metadata/产品域过滤。
