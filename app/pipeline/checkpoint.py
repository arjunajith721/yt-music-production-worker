"""Checkpoint documents that make stages and shots resumable."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from ..logging_setup import get_logger

logger = get_logger(__name__)


class Checkpoint(BaseModel):
    """Progress of one job: completed stages, rendered shots and named outputs.

    ``shots`` maps a shot index to an object-storage key and ``data`` maps a
    logical name (``music.wav``, ``scene.json``, ...) to a storage key, so a
    restarted worker can restore every intermediate artifact.
    """

    job_id: str
    stages: dict[str, str] = Field(default_factory=dict)
    shots: dict[str, str] = Field(default_factory=dict)
    data: dict[str, str] = Field(default_factory=dict)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def load(cls, path: Path) -> Checkpoint | None:
        if not path.is_file():
            return None
        try:
            return cls.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("ignoring corrupt checkpoint", extra={"path": str(path)})
            return None

    def save(self, path: Path) -> None:
        self.updated_at = datetime.now(UTC)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        os.replace(tmp, path)

    def is_stage_done(self, name: str) -> bool:
        return name in self.stages

    def mark_stage(self, name: str) -> None:
        self.stages[name] = datetime.now(UTC).isoformat()

    def as_metadata(self) -> dict[str, Any]:
        return json.loads(self.model_dump_json())
