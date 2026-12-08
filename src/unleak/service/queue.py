"""Stage dispatch over Redis Streams (Valkey in production).

One stream per worker pool, one consumer group per stream. Messages carry job
references only, never file bytes or keys. A worker that dies mid-task leaves
its message pending; another worker reclaims it with XAUTOCLAIM. A message that
keeps failing goes to the dead-letter stream and its job is failed.
"""

from __future__ import annotations

from dataclasses import dataclass

from unleak.core.contracts import TaskMessage

GROUP = "workers"
DEAD = "unleak:dead"


def stream_for(pool: str) -> str:
    return f"unleak:tasks:{pool}"


@dataclass
class Delivery:
    id: str
    task: TaskMessage
    deliveries: int


class StreamQueue:
    def __init__(self, redis, pool: str = "cpu", max_deliveries: int = 3):
        self.r = redis
        self.stream = stream_for(pool)
        self.max_deliveries = max_deliveries
        try:
            self.r.xgroup_create(self.stream, GROUP, id="0", mkstream=True)
        except Exception as exc:  # BUSYGROUP: the group already exists
            if "BUSYGROUP" not in str(exc):
                raise

    def publish(self, task: TaskMessage) -> str:
        msg_id = self.r.xadd(self.stream, {"task": task.model_dump_json()}, maxlen=100_000)
        return msg_id.decode() if isinstance(msg_id, bytes) else msg_id

    def _decode(self, msg_id, fields) -> Delivery:
        mid = msg_id.decode() if isinstance(msg_id, bytes) else msg_id
        raw = fields.get(b"task") or fields.get("task")
        return Delivery(mid, TaskMessage.model_validate_json(raw), self._delivery_count(mid))

    def _delivery_count(self, msg_id: str) -> int:
        info = self.r.xpending_range(self.stream, GROUP, min=msg_id, max=msg_id, count=1)
        return int(info[0]["times_delivered"]) if info else 1

    def consume(self, consumer: str, count: int = 1, block_ms: int = 2000) -> list[Delivery]:
        resp = self.r.xreadgroup(GROUP, consumer, {self.stream: ">"}, count=count, block=block_ms)
        out = []
        for _stream, messages in resp or []:
            for msg_id, fields in messages:
                out.append(self._decode(msg_id, fields))
        return out

    def ack(self, delivery: Delivery) -> None:
        self.r.xack(self.stream, GROUP, delivery.id)
        self.r.xdel(self.stream, delivery.id)

    def reclaim(self, consumer: str, min_idle_ms: int = 60_000, count: int = 10) -> list[Delivery]:
        """Take over messages whose worker went silent."""
        resp = self.r.xautoclaim(self.stream, GROUP, consumer, min_idle_time=min_idle_ms,
                                 start_id="0-0", count=count)
        messages = resp[1] if len(resp) > 1 else []
        return [self._decode(mid, fields) for mid, fields in messages if fields]

    def dead_letter(self, delivery: Delivery, error: str) -> None:
        self.r.xadd(DEAD, {"task": delivery.task.model_dump_json(), "error": error[:200]},
                    maxlen=10_000)
        self.ack(delivery)

    def exhausted(self, delivery: Delivery) -> bool:
        return delivery.deliveries >= self.max_deliveries

    def depth(self) -> int:
        return int(self.r.xlen(self.stream))
