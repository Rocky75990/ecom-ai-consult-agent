# -*- coding: utf-8 -*-
"""消息队列单测（mq.py）：MemoryMQ 发布订阅、无订阅丢弃、停止；Kafka 降级。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mq import MemoryMQ, build_mq  # noqa: E402


def test_publish_subscribe_async_delivery():
    mq = MemoryMQ()
    received = []
    mq.subscribe("trace", lambda p: received.append(p))
    mq.start()
    try:
        mq.publish("trace", {"n": 1})
        deadline = time.time() + 3
        while time.time() < deadline and not received:
            time.sleep(0.02)
        assert received == [{"n": 1}]
    finally:
        mq.stop()


def test_publish_without_subscriber_dropped():
    mq = MemoryMQ()
    mq.start()
    try:
        mq.publish("没人订阅的 topic", {"x": 1})
        deadline = time.time() + 2
        while time.time() < deadline and mq.pending() > 0:
            time.sleep(0.02)
        assert mq.dropped() >= 1  # 无订阅者 → 丢弃并计数
    finally:
        mq.stop()


def test_handler_exception_does_not_kill_queue():
    mq = MemoryMQ()
    ok = []

    def bad(p):
        raise RuntimeError("boom")

    mq.subscribe("t", bad)
    mq.subscribe("t2", lambda p: ok.append(p))
    mq.start()
    try:
        mq.publish("t", {})
        mq.publish("t2", {})
        deadline = time.time() + 3
        while time.time() < deadline and not ok:
            time.sleep(0.02)
        assert ok == [{}]  # 单条失败不影响后续消息
    finally:
        mq.stop()


def test_build_mq_kafka_missing_dep_falls_back():
    # 本机无 confluent_kafka → 自动降级 memory
    mq = build_mq({"mq": {"provider": "kafka", "brokers": "localhost:9092"}})
    assert mq.name == "memory"


def test_build_mq_default_memory():
    assert build_mq({}).name == "memory"
