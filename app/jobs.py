"""Job persistence and lifecycle helpers.

Jobs are stored as JSON documents. The in-memory store is used for local
development / tests; the Redis store is used when ``REDIS_URL`` is set and
performs optimistic compare-and-set updates so the API (cancel requests) and
the worker (progress updates) never lose each other's writes.
"""

from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from datetime import datetime

from .config import Settings
from .logging_setup import get_logger
from .queue import JobQueue, new_job_id
from .schemas import STATE_PROGRESS, Artifact, JobRecord, JobRequest, JobState, utcnow

logger = get_logger(__name__)

Mutator = Callable[[JobRecord], None]


class JobNotFound(KeyError):
    pass


class JobConflict(Exception):
    pass


class JobStore(ABC):
    @abstractmethod
    async def connect(self) -> None: ...

    @abstractmethod
    async def close(self) -> None: ...

    @abstractmethod
    async def save(self, record: JobRecord) -> None: ...

    @abstractmethod
    async def get(self, job_id: str) -> JobRecord | None: ...

    @abstractmethod
    async def mutate(self, job_id: str, mutator: Mutator) -> JobRecord | None: ...


class MemoryJobStore(JobStore):
    def __init__(self) -> None:
        self._records: dict[str, JobRecord] = {}
        self._lock = asyncio.Lock()

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        self._records.clear()

    async def save(self, record: JobRecord) -> None:
        async with self._lock:
            self._records[record.id] = record.model_copy(deep=True)

    async def get(self, job_id: str) -> JobRecord | None:
        async with self._lock:
            record = self._records.get(job_id)
            return record.model_copy(deep=True) if record else None

    async def mutate(self, job_id: str, mutator: Mutator) -> JobRecord | None:
        async with self._lock:
            record = self._records.get(job_id)
            if record is None:
                return None
            mutator(record)
            record.updated_at = utcnow()
            self._records[job_id] = record.model_copy(deep=True)
            return record.model_copy(deep=True)


class RedisJobStore(JobStore):
    def __init__(self, url: str, ttl_seconds: int, prefix: str = "yt-music:job:") -> None:
        self.url = url
        self.ttl_seconds = ttl_seconds
        self.prefix = prefix
        self._redis = None

    async def connect(self) -> None:
        import redis.asyncio as redis

        self._redis = redis.from_url(self.url, decode_responses=True)
        await self._redis.ping()

    async def close(self) -> None:
        if self._redis is not None:
            await self._redis.aclose()
            self._redis = None

    def _key(self, job_id: str) -> str:
        return f"{self.prefix}{job_id}"

    async def save(self, record: JobRecord) -> None:
        assert self._redis is not None
        await self._redis.set(self._key(record.id), record.model_dump_json(), ex=self.ttl_seconds)

    async def get(self, job_id: str) -> JobRecord | None:
        assert self._redis is not None
        raw = await self._redis.get(self._key(job_id))
        return JobRecord.model_validate_json(raw) if raw else None

    async def mutate(self, job_id: str, mutator: Mutator) -> JobRecord | None:
        assert self._redis is not None
        # Optimistic CAS loop: WATCH the document, apply the mutator, write
        # back only if nobody else changed it in the meantime.
        for _ in range(10):
            async with self._redis.pipeline(transaction=True) as pipe:
                try:
                    await pipe.watch(self._key(job_id))
                    raw = await pipe.get(self._key(job_id))
                    if raw is None:
                        await pipe.unwatch()
                        return None
                    record = JobRecord.model_validate_json(raw)
                    mutator(record)
                    record.updated_at = utcnow()
                    pipe.multi()
                    pipe.set(self._key(job_id), record.model_dump_json(), ex=self.ttl_seconds)
                    await pipe.execute()
                    return record
                except Exception as exc:
                    from redis.exceptions import WatchError

                    if isinstance(exc, WatchError):
                        continue
                    raise
        raise JobConflict(f"could not update job {job_id}: too many concurrent writes")


class JobService:
    """High level job operations shared by the API and the pipeline."""

    def __init__(self, store: JobStore, queue: JobQueue, settings: Settings) -> None:
        self.store = store
        self.queue = queue
        self.settings = settings

    async def create(self, request: JobRequest, mock: bool) -> JobRecord:
        now = utcnow()
        record = JobRecord(
            id=new_job_id(),
            status=JobState.QUEUED,
            created_at=now,
            updated_at=now,
            request=request,
            mock=mock,
            progress=0.0,
        )
        await self.store.save(record)
        try:
            await self.queue.enqueue(record.id)
        except Exception:
            await self.store.mutate(
                record.id,
                lambda rec: _fail(rec, "could not enqueue job"),
            )
            raise
        logger.info("job created", extra={"job_id": record.id, "mock": mock})
        return record

    async def get(self, job_id: str) -> JobRecord:
        record = await self.store.get(job_id)
        if record is None:
            raise JobNotFound(job_id)
        return record

    async def cancel(self, job_id: str) -> JobRecord:
        def _cancel(record: JobRecord) -> None:
            if record.status.terminal:
                raise JobConflict(f"job is already {record.status.value}")
            record.cancel_requested = True
            if record.status == JobState.QUEUED:
                record.status = JobState.CANCELLED
                record.progress = 100.0
                record.message = "Job cancelled before it started"
            else:
                record.message = "Cancellation requested - the worker stops at the next safe checkpoint"

        record = await self.store.mutate(job_id, _cancel)
        if record is None:
            raise JobNotFound(job_id)
        logger.info("job cancellation requested", extra={"job_id": job_id, "status": record.status.value})
        return record

    async def update_status(
        self,
        job_id: str,
        status: JobState,
        *,
        progress: float | None = None,
        message: str | None = None,
        error: str | None = None,
        stage: str | None = None,
    ) -> JobRecord:
        def _update(record: JobRecord) -> None:
            record.status = status
            record.progress = STATE_PROGRESS.get(status, record.progress) if progress is None else progress
            if message is not None:
                record.message = message
            if error is not None:
                record.error = error
            if stage is not None:
                record.stage = stage

        record = await self.store.mutate(job_id, _update)
        if record is None:
            raise JobNotFound(job_id)
        return record

    async def set_progress(self, job_id: str, progress: float, message: str | None = None) -> JobRecord:
        def _update(record: JobRecord) -> None:
            record.progress = max(record.progress, progress)
            if message is not None:
                record.message = message

        record = await self.store.mutate(job_id, _update)
        if record is None:
            raise JobNotFound(job_id)
        return record

    async def increment_attempts(self, job_id: str) -> JobRecord:
        def _update(record: JobRecord) -> None:
            record.attempts += 1

        record = await self.store.mutate(job_id, _update)
        if record is None:
            raise JobNotFound(job_id)
        return record

    async def set_artifacts(self, job_id: str, artifacts: list[Artifact]) -> JobRecord:
        def _update(record: JobRecord) -> None:
            record.artifacts = artifacts

        record = await self.store.mutate(job_id, _update)
        if record is None:
            raise JobNotFound(job_id)
        return record

    async def complete(self, job_id: str, message: str = "Job completed") -> JobRecord:
        return await self.update_status(job_id, JobState.COMPLETED, progress=100.0, message=message)

    async def fail(self, job_id: str, error: str) -> JobRecord:
        return await self.update_status(job_id, JobState.FAILED, progress=100.0, error=error, message="Job failed")

    async def mark_cancelled(self, job_id: str) -> JobRecord:
        return await self.update_status(
            job_id, JobState.CANCELLED, progress=100.0, message="Job cancelled"
        )

    async def requeue(self, job_id: str) -> None:
        await self.queue.enqueue(job_id)


def _fail(record: JobRecord, error: str) -> None:
    record.status = JobState.FAILED
    record.error = error
    record.progress = 100.0


def job_to_json(record: JobRecord) -> str:
    return record.model_dump_json()


def job_from_json(raw: str) -> JobRecord:
    return JobRecord.model_validate(json.loads(raw))


def elapsed_seconds(record: JobRecord) -> float:
    end: datetime = record.updated_at
    return max(0.0, (end - record.created_at).total_seconds())
