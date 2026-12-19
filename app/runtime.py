"""Runtime container: wires settings, storage, queue, jobs, GPU and worker."""

from __future__ import annotations

import time
from pathlib import Path

from .config import Settings
from .gpu import GPUModelManager
from .jobs import JobService, JobStore, MemoryJobStore, RedisJobStore
from .logging_setup import get_logger
from .pipeline.orchestrator import MusicVideoPipeline
from .queue import JobQueue, create_queue
from .storage import ObjectStorage, create_storage
from .worker import Worker

logger = get_logger(__name__)


def create_job_store(settings: Settings) -> JobStore:
    if settings.redis_url:
        return RedisJobStore(settings.redis_url, settings.job_ttl_seconds)
    return MemoryJobStore()


class Runtime:
    """Owns all long-lived services for one process."""

    def __init__(self, settings: Settings, *, queue: JobQueue | None = None, store: JobStore | None = None,
                 storage: ObjectStorage | None = None, gpu: GPUModelManager | None = None) -> None:
        self.settings = settings
        self.storage = storage or create_storage(settings)
        self.queue = queue or create_queue(settings)
        self.job_store = store or create_job_store(settings)
        self.gpu = gpu or GPUModelManager(settings, mock=settings.mock_mode)
        self.jobs = JobService(self.job_store, self.queue, settings)
        self.pipeline = MusicVideoPipeline(settings, self.storage, self.gpu, self.jobs)
        self.worker: Worker | None = None
        self.started_at = time.monotonic()
        self._started = False

    @property
    def uptime_seconds(self) -> float:
        return time.monotonic() - self.started_at

    @property
    def effective_mock(self) -> bool:
        return self.settings.mock_mode or (
            self.settings.auto_mock_without_gpu and not self.gpu.available
        )

    async def startup(self, role: str = "api") -> None:
        if self._started:
            return
        data_dir = self.settings.data_dir
        for path in (data_dir, self.settings.objects_dir, self.settings.work_dir, self.settings.jobs_work_dir):
            Path(path).mkdir(parents=True, exist_ok=True)
        await self.job_store.connect()
        await self.queue.connect()

        start_worker = self.settings.worker_mode == "embedded" or (
            role == "worker" and self.settings.worker_mode == "standalone"
        )
        if start_worker:
            self.worker = Worker(self.settings, self.queue, self.jobs, self.pipeline)
            await self.worker.start()
        self._started = True
        logger.info(
            "runtime started",
            extra={
                "role": role,
                "mock": self.effective_mock,
                "queue": self.queue.backend,
                "storage": self.storage.backend,
                "worker": bool(self.worker),
            },
        )

    async def shutdown(self) -> None:
        if not self._started:
            return
        if self.worker is not None:
            await self.worker.stop()
            self.worker = None
        await self.queue.close()
        await self.job_store.close()
        self._started = False
        logger.info("runtime stopped")
