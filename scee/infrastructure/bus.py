"""Asynchronous event bus.

The synopsis specifies Kafka for asynchronous service-to-service messaging
(analytics, notifications, ML pipeline events). `InProcessBus` implements the
same publish/subscribe contract without external brokers; `KafkaBus` is the
production adapter.
"""

from __future__ import annotations

import queue
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Protocol

from .logging import get_logger

log = get_logger("scee.bus")

# Canonical topic names, mirrored by the analytics and notification consumers.
TOPIC_EVENT_CREATED = "event.created"
TOPIC_EVENT_UPDATED = "event.updated"
TOPIC_REGISTRATION = "registration.created"
TOPIC_REGISTRATION_CANCELLED = "registration.cancelled"
TOPIC_CHECKIN = "attendance.checkin"
TOPIC_OCCUPANCY = "venue.occupancy"
TOPIC_FEEDBACK = "feedback.submitted"
TOPIC_NOTIFY = "notification.requested"
TOPIC_MODEL_REFRESH = "ml.refresh_requested"


@dataclass
class Message:
    topic: str
    payload: dict[str, Any]
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


Handler = Callable[[Message], None]


class Bus(Protocol):
    def subscribe(self, topic: str, handler: Handler) -> None: ...
    def publish(self, topic: str, payload: dict[str, Any]) -> None: ...
    def start(self) -> None: ...
    def stop(self) -> None: ...


class InProcessBus:
    """Background-thread pub/sub with a bounded replay log for observability."""

    def __init__(self, replay_size: int = 500) -> None:
        self._handlers: dict[str, list[Handler]] = {}
        self._queue: queue.Queue[Message | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._recent: deque[Message] = deque(maxlen=replay_size)
        self._lock = threading.RLock()
        self.processed = 0

    def subscribe(self, topic: str, handler: Handler) -> None:
        with self._lock:
            self._handlers.setdefault(topic, []).append(handler)

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        message = Message(topic=topic, payload=payload)
        self._recent.append(message)
        self._queue.put(message)

    def start(self) -> None:
        if self._worker and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._run, name="scee-bus", daemon=True)
        self._worker.start()
        log.info("in-process event bus started")

    def stop(self) -> None:
        self._queue.put(None)
        if self._worker:
            self._worker.join(timeout=3)

    def drain(self, timeout: float = 5.0) -> None:
        """Block until queued messages are consumed (used by tests)."""
        deadline = threading.Event()
        threading.Timer(timeout, deadline.set).start()
        while not self._queue.empty() and not deadline.is_set():
            threading.Event().wait(0.01)
        threading.Event().wait(0.05)

    def _run(self) -> None:
        while True:
            message = self._queue.get()
            if message is None:
                return
            with self._lock:
                handlers = list(self._handlers.get(message.topic, ()))
            for handler in handlers:
                try:
                    handler(message)
                except Exception:
                    log.exception("handler failed for topic %s", message.topic)
            self.processed += 1

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return [
            {"topic": m.topic, "payload": m.payload, "created_at": m.created_at.isoformat()}
            for m in list(self._recent)[-limit:][::-1]
        ]


class KafkaBus(InProcessBus):  # pragma: no cover - requires a live broker
    """Publishes to Kafka while still dispatching to local subscribers."""

    def __init__(self, brokers: str, replay_size: int = 500) -> None:
        super().__init__(replay_size=replay_size)
        from confluent_kafka import Producer  # type: ignore

        self._producer = Producer({"bootstrap.servers": brokers})

    def publish(self, topic: str, payload: dict[str, Any]) -> None:
        import json

        self._producer.produce(topic, json.dumps(payload, default=str).encode())
        self._producer.poll(0)
        super().publish(topic, payload)


def build_bus(url: str) -> InProcessBus:
    if url.startswith("kafka://"):
        try:
            return KafkaBus(url.replace("kafka://", "", 1))
        except Exception:
            log.warning("Kafka unavailable, using in-process bus")
    return InProcessBus()
