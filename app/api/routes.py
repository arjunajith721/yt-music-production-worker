"""FastAPI routes: health, GPU status and the job lifecycle."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse, RedirectResponse

from ..auth import require_api_key
from ..jobs import JobConflict, JobNotFound
from ..runtime import Runtime
from ..schemas import (
    GPUSnapshot,
    HealthResponse,
    JobAccepted,
    JobRecord,
    JobRequest,
    JobResult,
    JobState,
)
from ..storage import LocalObjectStorage, sanitize_filename

public_router = APIRouter()
protected_router = APIRouter(dependencies=[Depends(require_api_key)])


def get_runtime(request: Request) -> Runtime:
    return request.app.state.runtime


@public_router.get("/health", response_model=HealthResponse, tags=["ops"])
async def health(request: Request) -> HealthResponse:
    runtime = get_runtime(request)
    gpu = runtime.gpu.snapshot()
    return HealthResponse(
        status="ok",
        service=runtime.settings.app_name,
        version=runtime.settings.app_version,
        uptime_seconds=round(runtime.uptime_seconds, 2),
        worker_mode=runtime.settings.worker_mode,
        mock_mode=runtime.effective_mock,
        gpu_available=gpu.available,
        gpu_name=gpu.devices[0]["name"] if gpu.devices else None,
        storage_backend=runtime.storage.backend,
        queue_backend=runtime.queue.backend,
        active_jobs=len(gpu.loaded_models),
    )


@protected_router.get("/gpu", response_model=GPUSnapshot, tags=["ops"])
async def gpu_status(request: Request) -> GPUSnapshot:
    return get_runtime(request).gpu.snapshot()


@protected_router.post(
    "/jobs",
    response_model=JobAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["jobs"],
)
async def create_job(payload: JobRequest, request: Request) -> JobAccepted:
    runtime = get_runtime(request)
    settings = runtime.settings
    if payload.monetized and not (settings.model_licenses_accepted and settings.commercial_use_allowed):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Monetized generation is disabled until the operator verifies the licenses of every "
                "model in use and sets MODEL_LICENSES_ACCEPTED=true and COMMERCIAL_USE_ALLOWED=true."
            ),
        )
    if payload.use_wan and not settings.allow_wan:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Wan video generation is disabled on this worker (ALLOW_WAN=false)",
        )
    if len(payload.assets) > settings.max_assets_per_job:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"too many assets: {len(payload.assets)} > {settings.max_assets_per_job}",
        )
    if payload.shots is not None and payload.shots > settings.max_shots:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"too many shots: {payload.shots} > {settings.max_shots}",
        )
    record = await runtime.jobs.create(payload, mock=runtime.effective_mock)
    return JobAccepted(
        job_id=record.id,
        status=record.status,
        created_at=record.created_at,
        mock=record.mock,
    )


@protected_router.get("/jobs/{job_id}", response_model=JobRecord, tags=["jobs"])
async def get_job(job_id: str, request: Request) -> JobRecord:
    try:
        return await get_runtime(request).jobs.get(job_id)
    except JobNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job not found") from None


@protected_router.post("/jobs/{job_id}/cancel", response_model=JobRecord, tags=["jobs"])
async def cancel_job(job_id: str, request: Request) -> JobRecord:
    try:
        return await get_runtime(request).jobs.cancel(job_id)
    except JobNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job not found") from None
    except JobConflict as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from None


@protected_router.get("/jobs/{job_id}/result", response_model=JobResult, tags=["jobs"])
async def get_job_result(job_id: str, request: Request) -> JobResult:
    runtime = get_runtime(request)
    try:
        record = await runtime.jobs.get(job_id)
    except JobNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job not found") from None
    if record.status != JobState.COMPLETED:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": "job is not completed yet", "status": record.status.value},
        )
    artifacts = []
    for artifact in record.artifacts:
        url = runtime.storage.presigned_url(artifact.key)
        if url is None:
            url = f"/jobs/{record.id}/artifacts/{artifact.name}"
        artifacts.append(artifact.model_copy(update={"url": url}))
    return JobResult(
        job_id=record.id,
        status=record.status,
        mock=record.mock,
        completed_at=record.updated_at,
        artifacts=artifacts,
        metadata={
            "title": record.request.title,
            "language": record.request.language,
            "genre": record.request.genre,
            "duration_seconds": record.request.duration_seconds,
            "resolution": record.request.resolution,
            "mock": record.mock,
        },
    )


@protected_router.get("/jobs/{job_id}/artifacts/{filename}", tags=["jobs"])
async def download_artifact(job_id: str, filename: str, request: Request):
    runtime = get_runtime(request)
    try:
        record = await runtime.jobs.get(job_id)
    except JobNotFound:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job not found") from None
    safe_name = sanitize_filename(filename)
    artifact = next((entry for entry in record.artifacts if entry.name == safe_name), None)
    if artifact is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="artifact not found")
    storage = runtime.storage
    if isinstance(storage, LocalObjectStorage):
        path = storage.local_path(artifact.key)
        if not path.is_file():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="artifact file missing")
        return FileResponse(path, media_type=artifact.content_type, filename=artifact.name)
    presigned = storage.presigned_url(artifact.key)
    if presigned is None:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail="could not sign artifact url")
    return RedirectResponse(presigned)
