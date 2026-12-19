"""Application settings loaded from environment variables / .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration.

    Values are read from environment variables (case-insensitive) and an
    optional ``.env`` file. Secrets are never given defaults.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- application -------------------------------------------------------
    app_name: str = "yt-music-production-worker"
    app_version: str = "0.1.0"
    app_env: Literal["development", "production", "test"] = "development"
    log_level: str = "INFO"
    log_json: bool = True
    api_key: str = ""
    api_key_header: str = "X-API-Key"
    host: str = "::"
    port: int = Field(default=8000, ge=1, le=65535)

    # --- storage -----------------------------------------------------------
    data_dir: Path = Path("data")
    storage_backend: Literal["local", "s3"] = "local"
    s3_bucket: str = ""
    s3_endpoint_url: str = ""
    s3_region: str = "us-east-1"
    s3_access_key_id: str = ""
    s3_secret_access_key: str = ""

    # --- queue / worker ----------------------------------------------------
    redis_url: str = ""
    queue_name: str = "yt-music-jobs"
    job_ttl_seconds: int = Field(default=7 * 24 * 3600, ge=60)
    worker_mode: Literal["embedded", "standalone", "disabled"] = "embedded"
    worker_concurrency: int = Field(default=1, ge=1, le=16)
    job_timeout_seconds: int = Field(default=7200, ge=60)
    max_job_attempts: int = Field(default=3, ge=1, le=10)
    stage_max_attempts: int = Field(default=2, ge=1, le=5)
    queue_poll_timeout_seconds: int = Field(default=5, ge=1, le=60)

    # --- GPU ---------------------------------------------------------------
    gpu_enabled: bool = True
    gpu_model_slots: int = Field(default=1, ge=1, le=4)
    gpu_memory_limit_mb: int = Field(default=0, ge=0)
    release_models_after_stage: bool = True

    # --- execution ---------------------------------------------------------
    mock_mode: bool = False
    auto_mock_without_gpu: bool = False
    blender_bin: str = "blender"
    ffmpeg_bin: str = "ffmpeg"
    ffprobe_bin: str = "ffprobe"
    models_dir: Path | None = None
    hf_home: Path | None = None
    allow_local_asset_paths: bool = False
    allow_private_asset_hosts: bool = False
    max_asset_bytes: int = Field(default=2 * 1024**3, ge=1024)
    max_assets_per_job: int = Field(default=16, ge=0, le=64)

    # --- rendering defaults ------------------------------------------------
    default_resolution: Literal["1080p", "4k"] = "1080p"
    default_fps: int = Field(default=30, ge=12, le=60)
    blender_render_engine: str = "BLENDER_EEVEE_NEXT"
    render_samples: int = Field(default=32, ge=1, le=512)
    max_shots: int = Field(default=60, ge=1, le=240)
    upscale_final_to_4k: bool = False

    # --- model adapters ----------------------------------------------------
    ace_step_model_id: str = ""
    ace_step_command: str = ""
    ace_step_vram_mb: int = Field(default=0, ge=0)
    wan_model_id: str = ""
    wan_command: str = ""
    wan_vram_mb: int = Field(default=0, ge=0)
    allow_wan: bool = True

    # --- licensing ---------------------------------------------------------
    model_licenses_accepted: bool = False
    commercial_use_allowed: bool = False

    @field_validator("models_dir", "hf_home", mode="before")
    @classmethod
    def _empty_optional_path(cls, value):
        # An empty MODELS_DIR= / HF_HOME= line in .env means "use the default".
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @model_validator(mode="after")
    def _validate_combinations(self) -> Settings:
        if self.app_env == "production" and not self.api_key:
            raise ValueError("API_KEY must be set when APP_ENV=production")
        if self.storage_backend == "s3":
            missing: list[str] = []
            if not self.s3_bucket:
                missing.append("S3_BUCKET")
            if not self.s3_region:
                missing.append("S3_REGION (use 'auto' for Cloudflare R2)")
            if self.s3_endpoint_url:
                if not self.s3_endpoint_url.startswith(("http://", "https://")):
                    raise ValueError("S3_ENDPOINT_URL must be an http(s) URL")
                # A custom endpoint (R2, MinIO, ...) cannot use an instance role.
                if not self.s3_access_key_id:
                    missing.append("S3_ACCESS_KEY_ID")
                if not self.s3_secret_access_key:
                    missing.append("S3_SECRET_ACCESS_KEY")
            if missing:
                raise ValueError(
                    "STORAGE_BACKEND=s3 is missing required configuration: " + ", ".join(missing)
                )
        return self

    # --- derived paths -----------------------------------------------------
    @property
    def effective_models_dir(self) -> Path:
        return self.models_dir if self.models_dir is not None else self.data_dir / "models"

    @property
    def effective_hf_home(self) -> Path:
        """Persistent Hugging Face cache used for runtime model downloads."""
        return self.hf_home if self.hf_home is not None else self.effective_models_dir / "huggingface"

    @property
    def objects_dir(self) -> Path:
        return self.data_dir / "objects"

    @property
    def work_dir(self) -> Path:
        return self.data_dir / "work"

    @property
    def jobs_work_dir(self) -> Path:
        return self.work_dir / "jobs"
