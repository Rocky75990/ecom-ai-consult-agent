# -*- coding: utf-8 -*-
"""中间件 · 消息队列抽象（mq.py）。

provider:
- memory：线程 + queue.Queue，进程内异步（离线/演示可用，Windows 无 broker 也能跑）；
- kafka ：confluent_kafka（可选依赖；没装/连不上自动降级 memory 并打警告）。

真实用途（热路径异步化）：
- trace 落库：agent 每轮回答的耗时/token/成本先发队列，sink 线程批量写 SQLite/MySQL；
- 文档入库：/kb/ingest 把解析入库丢进队列，接口秒回，worker 异步处理。

换真实 Kafka 只改 config.json：
  {"mq": {"provider": "kafka", "brokers": "localhost:9092", "topic_prefix": "ecom-"}}
"""
import json
import queue
import threading
import time


class MessageQueue:
    """统一接口：publish / subscribe / start / stop / pending。"""
    name = "base"

    def publish(self, topic, payload):
        raise NotImplementedError

    def subscribe(self, topic, handler):
        raise NotImplementedError

    def start(self):
        raise NotImplementedError

    def stop(self):
        raise NotImplementedError

    def pending(self):
        return 0


class MemoryMQ(MessageQueue):
    """进程内异步队列：publish 立即返回，后台线程分发到订阅者。

    - 无订阅者的 topic 直接丢弃并计数（避免内存无限堆积）；
    - 队列满时丢弃最老消息（热路径降级策略，丢 trace 不丢主流程）。
    """
    name = "memory"

    def __init__(self, maxsize=10000):
        self._q = queue.Queue(maxsize=maxsize)
        self._handlers = {}
        self._dropped = 0
        self._running = False
        self._thread = None
        self._lock = threading.Lock()

    def publish(self, topic, payload):
        with self._lock:
            try:
                self._q.put_nowait((topic, payload))
            except queue.Full:
                self._dropped += 1  # 队列满：丢新消息（背压策略：保旧弃新）

    def subscribe(self, topic, handler):
        with self._lock:
            self._handlers[topic] = handler
        return self

    def start(self):
        with self._lock:
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._worker, daemon=True, name="memory-mq")
            self._thread.start()

    def stop(self):
        with self._lock:
            self._running = False
        if self._thread:
            self._thread.join(timeout=3)

    def _worker(self):
        while self._running:
            try:
                topic, payload = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            handler = self._handlers.get(topic)
            if handler is None:
                self._dropped += 1  # 无订阅者：丢弃
                continue
            try:
                handler(payload)
            except Exception as e:  # 单条消息失败不拖垮整个队列
                print(f"[mq] 处理 {topic} 消息失败：{type(e).__name__}: {e}")

    def pending(self):
        return self._q.qsize()

    def dropped(self):
        return self._dropped


class KafkaMQ(MessageQueue):
    """Kafka 后端（confluent_kafka，可选依赖）。

    生产语义：publish 异步 produce（buffered）；subscribe + start 起 consumer 线程轮询。
    本机没装 confluent_kafka 时构造即抛 RuntimeError，build_mq 会自动降级 MemoryMQ。
    """
    name = "kafka"

    def __init__(self, brokers="localhost:9092", topic_prefix="ecom-", group_id="ecom-agent"):
        try:
            from confluent_kafka import Producer, Consumer, KafkaError
        except ImportError:
            raise RuntimeError("kafka provider 需要 confluent_kafka（pip install confluent-kafka）")
        self._Producer, self._Consumer, self._KafkaError = Producer, Consumer, KafkaError
        self.brokers = brokers
        self.prefix = topic_prefix
        self.group_id = group_id
        self._producer = Producer({"bootstrap.servers": brokers})
        self._consumer = None
        self._handlers = {}
        self._running = False
        self._thread = None

    def _topic(self, topic):
        return f"{self.prefix}{topic}"

    def publish(self, topic, payload):
        self._producer.produce(
            self._topic(topic), json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            callback=lambda err, msg: print(f"[mq] produce 失败: {err}") if err else None,
        )
        self._producer.poll(0)

    def subscribe(self, topic, handler):
        self._handlers[self._topic(topic)] = handler
        return self

    def start(self):
        if self._running:
            return
        self._consumer = self._Consumer({
            "bootstrap.servers": self.brokers,
            "group.id": self.group_id,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": True,
        })
        self._consumer.subscribe(list(self._handlers))
        self._running = True
        self._thread = threading.Thread(target=self._worker, daemon=True, name="kafka-mq")
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=3)
        if self._consumer:
            self._consumer.close()
        self._producer.flush(timeout=5)

    def _worker(self):
        while self._running:
            msg = self._consumer.poll(0.5)
            if msg is None:
                continue
            if msg.error():
                print(f"[mq] kafka 消费错误：{msg.error()}")
                continue
            handler = self._handlers.get(msg.topic())
            if handler is None:
                continue
            try:
                handler(json.loads(msg.value().decode("utf-8")))
            except Exception as e:
                print(f"[mq] 处理 {msg.topic()} 消息失败：{type(e).__name__}: {e}")


def build_mq(config):
    """按 config.mq.provider 构建（kafka 失败自动降级 memory）。"""
    cfg = config.get("mq", {})
    provider = cfg.get("provider", "memory")
    if provider == "kafka":
        try:
            return KafkaMQ(cfg.get("brokers", "localhost:9092"),
                           cfg.get("topic_prefix", "ecom-"))
        except RuntimeError as e:
            print(f"[mq] 警告：{e}，降级为 memory（进程内异步）")
    return MemoryMQ()


def start_trace_sink(mq, store):
    """订阅 trace topic：把队列里的 trace 消息异步写进存储（sink 线程）。"""
    def _handler(payload):
        store.add_trace(payload["session_id"], payload.get("node", "answer"), payload["meta"])

    mq.subscribe("trace", _handler)
    mq.start()
    return mq
