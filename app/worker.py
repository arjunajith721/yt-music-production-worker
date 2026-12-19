"""Background worker that consumes queued jobs and runs the pipeline."""

from __future__ import annotations

import asyncio

from .config import Settings
from .jobs import JobNotFound, JobService
from .logging_setup import get_logger, log_context
from .pipeline.orchestrator import MusicVideoPipeline
from .queue import JobQueue
from .schemas import JobState

logger = get_logger(__name__)


class Worker:
    """Consumes job ids from the queue and executes them with timeouts."""

    def __init__(
        self,
        settings: Settings,
        queue: JobQueue,
        jobs: JobService,
        pipeline: MusicVideoPipeline,
        concurrency: int | None = None,
    ) -> None:
        self.settings = settings
        self.queue = queue
        self.jobs = jobs
        self.pipeline = pipeline
        self.concurrency = concurrency or settings.worker_concurrency
        self._running = False
        self._tasks: list[asyncio.Task] = []

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._tasks = [
            asyncio.create_task(self._loop(slot), name=f"worker-{slot}")
            for slot in range(self.concurrency)
        ]
        logger.info("worker started", extra={"concurrency": self.concurrency, "mock": self.settings.mock_mode})

    async def stop(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
        logger.info("worker stopped")

    @property
    def running(self) -> bool:
        return self._running

    async def _loop(self, slot: int) -> None:
        while self._running:
            try:
                job_id = await self.queue.dequeue(timeout=self.settings.queue_poll_timeout_seconds)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("queue dequeue failed", extra={"slot": slot})
                await asyncio.sleep(2)
                continue
            if not job_id:
                continue
            try:
                await self._process(job_id)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("unexpected error processing job", extra={"job_id": job_id})
            finally:
                try:
                    await self.queue.ack(job_id)
                except Exception:
                    logger.exception("failed to ack job", extra={"job_id": job_id})

    async def _process(self, job_id: str) -> None:
        try:
            record = await self.jobs.get(job_id)
        except JobNotFound:
            logger.warning("queued job no longer exists", extra={"job_id": job_id})
            return
        if record.status.terminal:
            logger.info("job already finished, skipping", extra={"job_id": job_id, "status": record.status.value})
            return

        with log_context(job_id=job_id):
            try:
                record = await asyncio.wait_for(
                    self.pipeline.run(job_id), timeout=self.settings.job_timeout_seconds
                )
            except TimeoutError:
                logger.error("job timed out", extra={"timeout": self.settings.job_timeout_seconds})
                record = await self.jobs.fail(job_id, f"Job timed out after {self.settings.job_timeout_seconds}s")
            except asyncio.CancelledError:
                await self._requeue_after_shutdown(job_id)
                raise

            if record.status == JobState.FAILED and record.attempts < self.settings.max_job_attempts:
                logger.warning(
                    "requeueing failed job",
                    extra={"attempt": record.attempts, "max_attempts": self.settings.max_job_attempts},
                )
                await self.jobs.update_status(job_id, JobState.QUEUED, message="Retry scheduled after failure")
                await self.queue.enqueue(job_id)

    async def _requeue_after_shutdown(self, job_id: str) -> None:
        try:
            record = await self.jobs.get(job_id)
            if not record.status.terminal:
                await self.jobs.update_status(job_id, JobState.QUEUED, message="Worker shutdown, job requeued")
                await self.queue.enqueue(job_id)
        except Exception:
            logger.exception("failed to requeue job on shutdown", extra={"job_id": job_id})
