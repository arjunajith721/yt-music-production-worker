"""Shared pipeline primitives: stage base class, context and errors."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from ..config import Settings
from ..gpu import GPUModelManager
from ..jobs import JobService
from ..schemas import JobRecord, JobRequest, JobState
from ..storage import ObjectStorage, safe_join
from .checkpoint import Checkpoint


class JobCancelled(Exception):
    """Raised when a cancellation request is observed at a safe checkpoint."""


class StageError(RuntimeError):
    def __init__(self, message: str, retryable: bool = True) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class StageContext:
    record: JobRecord
    settings: Settings
    storage: ObjectStorage
    gpu: GPUModelManager
    jobs: JobService
    workdir: Path
    checkpoint: Checkpoint
    mock: bool

    @property
    def job_id(self) -> str:
        return self.record.id

    @property
    def request(self) -> JobRequest:
        return self.record.request

    def path(self, *parts: str) -> Path:
        return safe_join(self.workdir, *parts)

    async def check_cancelled(self) -> None:
        record = await self.jobs.get(self.job_id)
        self.record = record
        if record.cancel_requested:
            raise JobCancelled(f"job {self.job_id} cancelled")

    async def progress(self, value: float, message: str | None = None) -> None:
        record = await self.jobs.set_progress(self.job_id, value, message)
        self.record = record

    async def save_checkpoint(self) -> None:
        local = self.workdir / "checkpoint.json"
        self.checkpoint.save(local)
        key = f"jobs/{self.job_id}/checkpoint.json"
        try:
            await asyncio.to_thread(self.storage.put_file, key, local)
        except Exception:
            from ..logging_setup import get_logger

            get_logger(__name__).exception("failed to back up checkpoint to object storage")

    async def persist(self, name: str, path: Path) -> str:
        """Copy an intermediate artifact to object storage and checkpoint it."""
        if not path.is_file():
            raise StageError(f"cannot persist missing file: {path}")
        key = f"jobs/{self.job_id}/work/{name.lstrip('/')}"
        await asyncio.to_thread(self.storage.put_file, key, path)
        self.checkpoint.data[name] = key
        await self.save_checkpoint()
        return key

    async def ensure_local(self, name: str, path: Path) -> Path | None:
        """Restore a checkpointed intermediate artifact if it is not on disk."""
        if path.is_file():
            return path
        key = self.checkpoint.data.get(name)
        if not key:
            return None
        await asyncio.to_thread(self.storage.get_file, key, path)
        return path

    async def persist_shot(self, index: int, path: Path) -> str:
        key = f"jobs/{self.job_id}/work/shots/shot_{index:04d}{path.suffix}"
        await asyncio.to_thread(self.storage.put_file, key, path)
        self.checkpoint.shots[str(index)] = key
        await self.save_checkpoint()
        return key

    async def ensure_shot_local(self, index: int, path: Path) -> bool:
        if path.is_file():
            return True
        key = self.checkpoint.shots.get(str(index))
        if not key:
            return False
        if Path(key).suffix != path.suffix:
            return False
        await asyncio.to_thread(self.storage.get_file, key, path)
        return True


class Stage(ABC):
    name: str = "stage"
    status: JobState = JobState.QUEUED

    def enabled(self, ctx: StageContext) -> bool:
        return True

    @abstractmethod
    async def run(self, ctx: StageContext) -> None: ...
