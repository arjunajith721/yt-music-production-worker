"""Music generation adapters (ACE-Step 1.5 or the offline mock)."""

from __future__ import annotations

import json
import os
import shlex
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Settings
from ..logging_setup import get_logger
from .media import CommandError, run_command, sha256_file
from .mock_media import write_wav

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]


class MusicGenerationError(RuntimeError):
    pass


@dataclass
class MusicRequest:
    prompt: str
    lyrics: str
    language: str
    genre: str
    duration: float
    seed: int | None
    output: Path
    lyrics_file: Path
    title: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class MusicResult:
    path: Path
    backend: str
    mock: bool
    metadata: dict[str, Any]


class MusicGenerator(ABC):
    backend = "abstract"

    @abstractmethod
    async def generate(self, request: MusicRequest) -> MusicResult: ...

    def unload(self) -> None:  # models can release VRAM here
        return None


class MockMusicGenerator(MusicGenerator):
    backend = "mock"

    async def generate(self, request: MusicRequest) -> MusicResult:
        write_wav(request.output, request.duration)
        return MusicResult(
            path=request.output,
            backend=self.backend,
            mock=True,
            metadata={
                "backend": "mock",
                "mock": True,
                "model": None,
                "duration_seconds": request.duration,
                "note": "MOCK_MODE placeholder audio - not AI generated music",
            },
        )


def _adapter_command(settings: Settings) -> list[str]:
    if settings.ace_step_command:
        return shlex.split(settings.ace_step_command, posix=(os.name != "nt"))
    wrapper = REPO_ROOT / "scripts" / "ace_step_generate.py"
    return [sys.executable, str(wrapper)]


class ACEStepMusicGenerator(MusicGenerator):
    """Runs ACE-Step in a subprocess through the configured command.

    The adapter never fakes success: if the command is missing, fails or does
    not produce an audio file, the stage fails with the tail of the model log.
    """

    backend = "ace-step"

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def generate(self, request: MusicRequest) -> MusicResult:
        if not self.settings.ace_step_model_id and not self.settings.ace_step_command:
            raise MusicGenerationError(
                "ACE-Step is not configured: set ACE_STEP_MODEL_ID (weights are downloaded at "
                "runtime and cached) or ACE_STEP_COMMAND (see scripts/ace_step_generate.py). "
                "Use MOCK_MODE=true to test without a GPU."
            )
        command = [
            *_adapter_command(self.settings),
            "--prompt", request.prompt,
            "--lyrics-file", str(request.lyrics_file),
            "--duration", str(round(request.duration)),
            "--output", str(request.output),
            "--language", request.language,
            "--genre", request.genre,
            "--title", request.title,
        ]
        if request.seed is not None:
            command += ["--seed", str(request.seed)]
        if self.settings.ace_step_model_id:
            command += ["--model-id", self.settings.ace_step_model_id]

        models_dir = self.settings.effective_models_dir
        env = {
            **os.environ,
            "MODELS_DIR": str(models_dir),
            "HF_HOME": str(self.settings.effective_hf_home),
        }
        log_path = request.output.parent / "ace_step.log"
        started = time.monotonic()
        try:
            await run_command(
                command,
                timeout=min(self.settings.job_timeout_seconds, 3600),
                log_path=log_path,
                env=env,
            )
        except CommandError as exc:
            raise MusicGenerationError(
                f"ACE-Step generation failed: {exc}\n{exc.log_tail}\nFull log: {log_path}"
            ) from exc
        wall_seconds = round(time.monotonic() - started, 2)
        if not request.output.is_file() or request.output.stat().st_size < 1024:
            raise MusicGenerationError(
                f"ACE-Step produced no usable audio at {request.output}. See {log_path}."
            )

        metadata: dict[str, Any] = {
            "backend": self.backend,
            "mock": False,
            "model": self.settings.ace_step_model_id or None,
            "duration_seconds": request.duration,
            "command_seconds": wall_seconds,
            "sha256": sha256_file(request.output),
            "size_bytes": request.output.stat().st_size,
        }
        # The wrapper records model variant, inference settings, sample rate,
        # generation time and peak VRAM in a sidecar next to the WAV.
        sidecar = request.output.with_suffix(request.output.suffix + ".meta.json")
        if sidecar.is_file():
            try:
                metadata.update(json.loads(sidecar.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                logger.warning("could not read ACE-Step metadata sidecar", extra={"path": str(sidecar)})
        metadata["backend"] = self.backend
        metadata["mock"] = False
        return MusicResult(path=request.output, backend=self.backend, mock=False, metadata=metadata)


def create_music_generator(settings: Settings, mock: bool) -> MusicGenerator:
    if mock:
        return MockMusicGenerator()
    return ACEStepMusicGenerator(settings)
