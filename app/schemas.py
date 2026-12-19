"""API / domain schemas shared by the HTTP layer, queue and pipeline."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def utcnow() -> datetime:
    return datetime.now(UTC)


class JobState(str, Enum):
    QUEUED = "queued"
    DOWNLOADING = "downloading"
    GENERATING_MUSIC = "generating_music"
    PREPARING_SCENE = "preparing_scene"
    RENDERING = "rendering"
    ASSEMBLING = "assembling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @property
    def terminal(self) -> bool:
        return self in (JobState.COMPLETED, JobState.FAILED, JobState.CANCELLED)


# Progress hint per state (0-100). Used by the pipeline to report progress.
STATE_PROGRESS: dict[JobState, float] = {
    JobState.QUEUED: 0,
    JobState.DOWNLOADING: 5,
    JobState.GENERATING_MUSIC: 10,
    JobState.PREPARING_SCENE: 45,
    JobState.RENDERING: 50,
    JobState.ASSEMBLING: 90,
    JobState.COMPLETED: 100,
    JobState.FAILED: 100,
    JobState.CANCELLED: 100,
}


class AssetKind(str, Enum):
    CHARACTER_FBX = "character_fbx"
    ANIMATION_FBX = "animation_fbx"
    ENVIRONMENT_BLEND = "environment_blend"
    ENVIRONMENT_FBX = "environment_fbx"
    TEXTURE = "texture"
    REFERENCE_AUDIO = "reference_audio"
    LYRICS = "lyrics"


class AssetSpec(BaseModel):
    """Reference to an input asset downloaded at the start of a job."""

    model_config = ConfigDict(extra="forbid")

    kind: AssetKind
    url: str = Field(min_length=1, max_length=2048)
    filename: str | None = Field(default=None, max_length=128)

    @field_validator("url")
    @classmethod
    def _url_scheme(cls, value: str) -> str:
        lowered = value.lower()
        if not lowered.startswith(("http://", "https://", "file://")):
            raise ValueError("asset url must use http(s):// or file://")
        return value

    @field_validator("filename")
    @classmethod
    def _filename(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if any(sep in value for sep in ("/", "\\")) or ".." in value:
            raise ValueError("filename must be a plain file name without path separators")
        return value


class JobRequest(BaseModel):
    """User supplied parameters for a music-video job."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    prompt: str = Field(default="", max_length=4000)
    genre: str = Field(default="cinematic pop", max_length=120)
    language: str = Field(default="ml", min_length=2, max_length=16, pattern=r"^[a-z]{2,3}(-[A-Za-z0-9]{2,8})?$")
    duration_seconds: int = Field(default=90, ge=30, le=180)
    lyrics: str | None = Field(default=None, max_length=20000)
    generate_lyrics: bool = False
    resolution: Literal["1080p", "4k"] = "1080p"
    fps: int = Field(default=30, ge=12, le=60)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    subtitles: bool = True
    use_wan: bool = False
    monetized: bool = False
    shots: int | None = Field(default=None, ge=1, le=240)
    assets: list[AssetSpec] = Field(default_factory=list, max_length=64)


class Artifact(BaseModel):
    name: str
    key: str
    size_bytes: int = 0
    content_type: str = "application/octet-stream"
    sha256: str | None = None
    mock: bool = False
    url: str | None = None


class JobRecord(BaseModel):
    """Durable job document stored in Redis or in memory."""

    model_config = ConfigDict(use_enum_values=False)

    id: str
    status: JobState
    created_at: datetime
    updated_at: datetime
    request: JobRequest
    progress: float = 0.0
    stage: str | None = None
    message: str | None = None
    error: str | None = None
    attempts: int = 0
    mock: bool = False
    cancel_requested: bool = False
    artifacts: list[Artifact] = Field(default_factory=list)

    @field_validator("progress")
    @classmethod
    def _progress_range(cls, value: float) -> float:
        return max(0.0, min(100.0, value))


class JobAccepted(BaseModel):
    job_id: str
    status: JobState
    created_at: datetime
    mock: bool


class JobResult(BaseModel):
    job_id: str
    status: JobState
    mock: bool
    completed_at: datetime | None = None
    artifacts: list[Artifact] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    version: str
    uptime_seconds: float
    worker_mode: str
    mock_mode: bool
    gpu_available: bool
    gpu_name: str | None = None
    storage_backend: str
    queue_backend: str
    active_jobs: int = 0


class GPUSnapshot(BaseModel):
    available: bool
    mock: bool
    devices: list[dict[str, Any]] = Field(default_factory=list)
    loaded_models: list[str] = Field(default_factory=list)
    model_slots: int = 1
    memory_limit_mb: int = 0
    release_after_stage: bool = True
    cpu_percent: float | None = None
    memory_percent: float | None = None


def utc_now_iso() -> str:
    return utcnow().isoformat()
