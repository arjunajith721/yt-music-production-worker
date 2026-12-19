"""Pipeline orchestration with stage retries and checkpoint recovery."""

from __future__ import annotations

import asyncio
from pathlib import Path

from ..config import Settings
from ..gpu import GPUModelManager
from ..jobs import JobService
from ..logging_setup import get_logger, log_context
from ..schemas import JobRecord
from ..storage import ObjectStorage, safe_join
from .base import JobCancelled, Stage, StageContext, StageError
from .checkpoint import Checkpoint
from .stages import default_stages

logger = get_logger(__name__)


class MusicVideoPipeline:
    """Runs one job through all enabled stages.

    The pipeline never raises for job-level failures: it records ``failed`` /
    ``cancelled`` on the job and returns the final record. Stage retries and
    the checkpoint make a re-queued job resume from the last good shot.
    """

    def __init__(
        self,
        settings: Settings,
        storage: ObjectStorage,
        gpu: GPUModelManager,
        jobs: JobService,
        stages: list[Stage] | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.gpu = gpu
        self.jobs = jobs
        self.stages = stages or default_stages()

    async def run(self, job_id: str) -> JobRecord:
        record = await self.jobs.get(job_id)
        if record.status.terminal:
            return record
        workdir = safe_join(self.settings.jobs_work_dir, job_id)
        workdir.mkdir(parents=True, exist_ok=True)
        checkpoint = await self._load_checkpoint(job_id, workdir)
        ctx = StageContext(
            record=record,
            settings=self.settings,
            storage=self.storage,
            gpu=self.gpu,
            jobs=self.jobs,
            workdir=workdir,
            checkpoint=checkpoint,
            mock=record.mock,
        )
        current_stage = "startup"
        with log_context(job_id=job_id, mock=record.mock):
            record = await self.jobs.increment_attempts(job_id)
            ctx.record = record
            logger.info("pipeline started", extra={"attempt": record.attempts})
            try:
                if record.cancel_requested:
                    return await self.jobs.mark_cancelled(job_id)
                for stage in self.stages:
                    if not stage.enabled(ctx):
                        continue
                    current_stage = stage.name
                    if checkpoint.is_stage_done(stage.name):
                        logger.info("stage checkpointed, skipping", extra={"stage": stage.name})
                        continue
                    await ctx.check_cancelled()
                    await self.jobs.update_status(
                        job_id,
                        stage.status,
                        message=f"Stage: {stage.name}",
                        stage=stage.name,
                    )
                    await self._run_stage_with_retries(stage, ctx)
                    checkpoint.mark_stage(stage.name)
                    await ctx.save_checkpoint()
                record = await self.jobs.complete(job_id)
                logger.info("pipeline completed")
                return record
            except JobCancelled:
                logger.info("pipeline cancelled")
                return await self.jobs.mark_cancelled(job_id)
            except StageError as exc:
                logger.error("pipeline failed", extra={"stage": current_stage, "error": str(exc)})
                return await self.jobs.fail(job_id, f"[{current_stage}] {exc}")
            except Exception as exc:
                logger.exception("pipeline crashed")
                return await self.jobs.fail(job_id, f"[{current_stage}] {type(exc).__name__}: {exc}")

    async def _run_stage_with_retries(self, stage: Stage, ctx: StageContext) -> None:
        max_attempts = ctx.settings.stage_max_attempts
        for attempt in range(1, max_attempts + 1):
            try:
                await stage.run(ctx)
                return
            except JobCancelled:
                raise
            except StageError as exc:
                if attempt >= max_attempts or not exc.retryable:
                    raise
                logger.warning(
                    "stage failed, retrying",
                    extra={"stage": stage.name, "attempt": attempt, "error": str(exc)},
                )
                await asyncio.sleep(min(2**attempt, 10))
            except Exception as exc:
                if attempt >= max_attempts:
                    raise StageError(f"{type(exc).__name__}: {exc}") from exc
                logger.exception("stage crashed, retrying", extra={"stage": stage.name, "attempt": attempt})
                await asyncio.sleep(min(2**attempt, 10))

    async def _load_checkpoint(self, job_id: str, workdir: Path) -> Checkpoint:
        path = workdir / "checkpoint.json"
        checkpoint = Checkpoint.load(path)
        if checkpoint is not None:
            return checkpoint
        key = f"jobs/{job_id}/checkpoint.json"
        try:
            if await asyncio.to_thread(self.storage.exists, key):
                await asyncio.to_thread(self.storage.get_file, key, path)
                checkpoint = Checkpoint.load(path)
        except Exception:
            logger.exception("failed to restore checkpoint", extra={"job_id": job_id})
        return checkpoint or Checkpoint(job_id=job_id)
