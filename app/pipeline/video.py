"""Optional AI video generation adapters (Wan 2.2 or the offline mock)."""

from __future__ import annotations

import os
import shlex
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import Settings
from ..logging_setup import get_logger
from .media import CommandError, FFmpeg, run_command
from .mock_media import write_png

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]


class VideoGenerationError(RuntimeError):
    pass


@dataclass
class VideoRequest:
    prompt: str
    duration: float
    output: Path
    width: int
    height: int
    fps: int
    seed: int | None = None
    reference_image: Path | None = None


@dataclass
class VideoResult:
    path: Path
    backend: str
    mock: bool
    metadata: dict[str, Any]


class VideoGenerator(ABC):
    backend = "abstract"

    @abstractmethod
    async def generate(self, request: VideoRequest) -> VideoResult: ...

    def unload(self) -> None:
        return None


class MockVideoGenerator(VideoGenerator):
    backend = "mock"

    def __init__(self, settings: Settings) -> None:
        self.ffmpeg = FFmpeg(settings.ffmpeg_bin, settings.ffprobe_bin)

    async def generate(self, request: VideoRequest) -> VideoResult:
        request.output.parent.mkdir(parents=True, exist_ok=True)
        if self.ffmpeg.available:
            await self.ffmpeg.make_color_clip(
                request.output,
                duration=request.duration,
                width=request.width,
                height=request.height,
                fps=request.fps,
                color="0x552266",
            )
        else:
            write_png(request.output.with_suffix(".png"), 320, 180, (85, 34, 102), (170, 68, 204))
        return VideoResult(
            path=request.output,
            backend=self.backend,
            mock=True,
            metadata={"backend": "mock", "mock": True, "note": "MOCK_MODE placeholder clip"},
        )


class WanVideoGenerator(VideoGenerator):
    """Runs Wan 2.2 through the configured command / wrapper script."""

    backend = "wan-2.2"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _command(self) -> list[str]:
        if self.settings.wan_command:
            return shlex.split(self.settings.wan_command, posix=(os.name != "nt"))
        return [sys.executable, str(REPO_ROOT / "scripts" / "wan_generate.py")]

    async def generate(self, request: VideoRequest) -> VideoResult:
        if not self.settings.wan_model_id and not self.settings.wan_command:
            raise VideoGenerationError(
                "Wan 2.2 is not configured: set WAN_MODEL_ID or WAN_COMMAND, or disable use_wan."
            )
        command = [
            *self._command(),
            "--prompt", request.prompt,
            "--duration", f"{request.duration:.2f}",
            "--width", str(request.width),
            "--height", str(request.height),
            "--fps", str(request.fps),
            "--output", str(request.output),
        ]
        if request.seed is not None:
            command += ["--seed", str(request.seed)]
        if request.reference_image is not None:
            command += ["--image", str(request.reference_image)]
        if self.settings.wan_model_id:
            command += ["--model-id", self.settings.wan_model_id]

        models_dir = self.settings.effective_models_dir
        env = {
            **os.environ,
            "MODELS_DIR": str(models_dir),
            "HF_HOME": os.environ.get("HF_HOME", str(models_dir / "huggingface")),
        }
        log_path = request.output.parent / "wan.log"
        try:
            await run_command(
                command,
                timeout=min(self.settings.job_timeout_seconds, 3600),
                log_path=log_path,
                env=env,
            )
        except CommandError as exc:
            raise VideoGenerationError(f"Wan generation failed: {exc}\n{exc.log_tail}\nFull log: {log_path}") from exc
        if not request.output.is_file() or request.output.stat().st_size < 1024:
            raise VideoGenerationError(f"Wan produced no usable video at {request.output}. See {log_path}.")
        return VideoResult(
            path=request.output,
            backend=self.backend,
            mock=False,
            metadata={"backend": self.backend, "mock": False, "model": self.settings.wan_model_id or None},
        )


def create_video_generator(settings: Settings, mock: bool) -> VideoGenerator:
    if mock:
        return MockVideoGenerator(settings)
    return WanVideoGenerator(settings)
