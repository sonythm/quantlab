"""Message bus for the quantlab agent team.

Every agent talks only through the bus: publish(topic, payload) / subscribe(topic, handler).
Every message is appended to results/bus.jsonl, so a whole run can be audited and replayed.
Handlers run one at a time in arrival order (deterministic); a failing handler is isolated,
logged as an `agent.error` message, and retried up to `retries` times without stopping the team.
"""
from __future__ import annotations

import json
import os
import time
import traceback
import uuid
from collections import defaultdict, deque
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Callable

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LOG = os.path.join(ROOT, "results", "bus.jsonl")


@dataclass
class Message:
    topic: str
    sender: str
    payload: dict[str, Any]
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    reply_to: str | None = None
    at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    attempt: int = 1


class Bus:
    def __init__(self, retries: int = 1, log_path: str = LOG):
        self.subs: dict[str, list[tuple[str, Callable[[Message], None]]]] = defaultdict(list)
        self.queue: deque[Message] = deque()
        self.retries = retries
        self.log_path = log_path
        self.history: list[Message] = []
        os.makedirs(os.path.dirname(log_path), exist_ok=True)

    def subscribe(self, topic: str, agent: str, handler: Callable[[Message], None]) -> None:
        self.subs[topic].append((agent, handler))

    def publish(self, topic: str, sender: str, payload: dict[str, Any] | None = None, reply_to: str | None = None) -> Message:
        m = Message(topic=topic, sender=sender, payload=payload or {}, reply_to=reply_to)
        self.queue.append(m)
        self.history.append(m)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(m), default=str) + "\n")
        return m

    def run(self, max_messages: int = 10_000) -> None:
        n = 0
        while self.queue and n < max_messages:
            m = self.queue.popleft()
            n += 1
            targets = self.subs.get(m.topic, []) + self.subs.get("*", [])
            for agent, h in targets:
                for attempt in range(1, self.retries + 2):
                    t0 = time.time()
                    try:
                        h(m)
                        break
                    except Exception as exc:  # isolate failures
                        err = {"agent": agent, "topic": m.topic, "message_id": m.id, "attempt": attempt, "error": repr(exc)[:500],
                               "trace": traceback.format_exc()[-1500:], "secs": round(time.time() - t0, 2)}
                        if attempt > self.retries:
                            self.publish("agent.error", agent, err, reply_to=m.id)
