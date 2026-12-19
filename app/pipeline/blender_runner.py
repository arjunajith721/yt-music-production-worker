"""Headless Blender invocation (build scene + render individual shots)."""

from __future__ import annotations

import sys
from pathlib import Path

from ..config import Settings
from ..logging_setup import get_logger
from .media import CommandError, executable_exists, run_command

logger = get_logger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
BLENDER_SCRIPTS = REPO_ROOT / "blender"


class BlenderError(RuntimeError):
    pass


class BlenderRunner:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def available(self) -> bool:
        return executable_exists(self.settings.blender_bin)

    def _require(self) -> None:
        if not self.available:
            raise BlenderError(
                f"Blender executable not found: {self.settings.blender_bin!r}. "
                "Install Blender 5.3 (see README) or set BLENDER_BIN, or run with MOCK_MODE=true."
            )

    async def build_scene(
        self,
        manifest: Path,
        output_blend: Path,
        log_path: Path,
        timeout: float = 1800,
    ) -> Path:
        self._require()
        script = BLENDER_SCRIPTS / "build_scene.py"
        if not script.is_file():
            raise BlenderError(f"Blender scene script missing: {script}")
        output_blend.parent.mkdir(parents=True, exist_ok=True)
        try:
            await run_command(
                [
                    self.settings.blender_bin, "-b", "--factory-startup",
                    "--python", str(script), "--",
                    "--manifest", str(manifest), "--output", str(output_blend),
                ],
                timeout=timeout,
                log_path=log_path,
            )
        except CommandError as exc:
            raise BlenderError(f"Blender scene build failed: {exc}\n{exc.log_tail}") from exc
        if not output_blend.is_file():
            raise BlenderError(f"Blender did not produce the scene file: {output_blend}")
        return output_blend

    async def render_shot(
        self,
        scene_blend: Path,
        manifest: Path,
        shot_index: int,
        output_path: Path,
        log_path: Path,
        timeout: float = 1800,
    ) -> Path:
        self._require()
        script = BLENDER_SCRIPTS / "render_shots.py"
        if not script.is_file():
            raise BlenderError(f"Blender render script missing: {script}")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            await run_command(
                [
                    self.settings.blender_bin, "-b", str(scene_blend),
                    "--python", str(script), "--",
                    "--manifest", str(manifest),
                    "--shot", str(shot_index),
                    "--output", str(output_path),
                ],
                timeout=timeout,
                log_path=log_path,
            )
        except CommandError as exc:
            raise BlenderError(f"Blender render failed for shot {shot_index}: {exc}\n{exc.log_tail}") from exc
        if not output_path.is_file() or output_path.stat().st_size == 0:
            raise BlenderError(f"Blender produced no output for shot {shot_index}")
        return output_path


def blender_python() -> str:
    """Interpreter Blender bundles (for docs / diagnostics only)."""
    return sys.executable
