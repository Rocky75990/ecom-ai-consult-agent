# -*- coding: utf-8 -*-
"""中间件演示：trace 异步落库（消息队列）。

运行：python demo_mq.py
效果：问答后 trace 先发队列、sink 线程再写 SQLite——热路径不等待落库。
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from env import load_env  # noqa: E402
load_env()

from agent import ConsultAgent  # noqa: E402
from memory import SessionStore  # noqa: E402
from mq import start_trace_sink  # noqa: E402


def main():
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    config["mq"] = {"provider": "memory", "enabled": True}  # 演示：内存队列（真实环境换 kafka）
    config["cache"]["provider"] = "memory"

    demo_db = ROOT / "demo_sessions.db"
    if demo_db.exists():
        demo_db.unlink()
    store = SessionStore(demo_db)

    agent = ConsultAgent(config, store=store)
    start_trace_sink(agent.mq, store)  # 订阅 trace topic + 起消费线程

    print("=" * 62)
    print("中间件 · trace 异步落库（消息队列）")
    print("=" * 62)
    t0 = time.time()
    ans = agent.answer("耳机续航多久", session_id="mq-s1")
    print(f"回答（{time.time() - t0:.2f}s）：{ans[:60]}")

    # 异步：稍等 sink 线程消费
    deadline = time.time() + 3
    while time.time() < deadline and not store.traces("mq-s1"):
        time.sleep(0.05)

    traces = store.traces("mq-s1")
    if traces:
        m = json.loads(traces[0]["meta"])
        print(f"trace 已异步落库：intent={m.get('intent')} latency={m.get('latency_ms')}ms "
              f"tokens {m.get('tokens_in')}+{m.get('tokens_out')} cost ¥{m.get('cost_yuan')}")
    else:
        print("trace 未落库（队列消费异常）")

    agent.mq.stop()
    store.close()


if __name__ == "__main__":
    main()
