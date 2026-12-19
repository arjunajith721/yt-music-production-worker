"""Job queue abstractions.

Default deployment uses the in-process asyncio queue (single container with
an embedded worker). Setting ``REDIS_URL`` switches to a Redis list based
queue so the API and one or more worker containers can share work - this is
also the integration point for Salad Kelpie: Kelpie's interface changes over
time, so the Redis queue is the stable, verified interface and Kelpie can be
wired in behind the same ``JobQueue`` protocol once its current API has been
verified against the deployed version.
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod

from .config import Settings
from .logging_setup import get_logger

logger = get_logger(__name__)


class JobQueue(ABC):
    backend: str = "abstract"

    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def enqueue(self, job_id: str) -> None: ...

    @abstractmethod
    async def dequeue(self, timeout: float = 5.0) -> str | None: ...

    @abstractmethod
    async def ack(self, job_id: str) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    async def requeue(self, job_id: str) -> None:
        await self.enqueue(job_id)


class MemoryJobQueue(JobQueue):
    backend = "memory"

    def __init__(self) -> None:
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._in_flight: set[str] = set()

    async def connect(self) -> None:
        return None

    async def enqueue(self, job_id: str) -> None:
        await self._queue.put(job_id)

    async def dequeue(self, timeout: float = 5.0) -> str | None:
        try:
            job_id = await asyncio.wait_for(self._queue.get(), timeout=timeout)
        except TimeoutError:
            return None
        self._in_flight.add(job_id)
        return job_id

    async def ack(self, job_id: str) -> None:
        self._in_flight.discard(job_id)

    async def close(self) -> None:
        while not self._queue.empty():
            self._queue.get_nowait()


class RedisJobQueue(JobQueue):
    """Reliable Redis list queue with a processing list.

    ``BRPOPLPUSH`` moves a job atomically from the pending list to a
    processing list; ``ack`` removes it. Jobs left in processing (worker
    crash) can be recovered with :meth:`requeue_stale`.
    """

    backend = "redis"

    def __init__(self, url: str, name: str) -> None:
        self.url = url
        self.name = name
        self.pending = f"{name}:pending"
        self.processing = f"{name}:processing"
        self._redis = None

    async def connect(self) -> None:
        import redis.asyncio as redis

        self._redis = redis.from_url(self.url, decode_responses=True)
        await self._redis.ping()
        logger.info("connected to redis queue", extra={"queue": self.name})

    async def enqueue(self, job_id: str) -> None:
        assert self._redis is not None
        await self._redis.lpush(self.pending, job_id)

    async def dequeue(self, timeout: float = 5.0) -> str | None:
        assert self._redis is not None
        item = await self._redis.brpoplpush(self.pending, self.processing, timeout=int(max(1, timeout)))
        return item

    async def ack(self, job_id: str) -> None:
        assert self._redis is not None
        await self._redis.lrem(self.processing, 1, job_id)

    async def requeue_stale(self, limit: int = 100) -> int:
        """Move jobs stuck in the processing list back to pending."""
        assert self._redis is not None
        moved = 0
        for _ in range(limit):
            item = await self._redis.rpoplpush(self.processing, self.pending)
            if item is None:
                break
            moved += 1
        return moved

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None


def create_queue(settings: Settings, memory_queue: MemoryJobQueue | None = None) -> JobQueue:
    if settings.redis_url:
        return RedisJobQueue(settings.redis_url, settings.queue_name)
    return memory_queue or MemoryJobQueue()


def new_job_id() -> str:
    return uuid.uuid4().hex
