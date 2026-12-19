import json
import shutil

import pytest

from app.pipeline.media import CommandError, FFmpeg
from app.runtime import Runtime
from app.schemas import JobRequest, JobState

from .conftest import make_settings

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")


async def test_render_resumes_from_checkpoint(tmp_path, monkeypatch):
    settings = make_settings(tmp_path, stage_max_attempts=1)
    runtime = Runtime(settings)
    await runtime.startup(role="api")
    try:
        created = await runtime.jobs.create(
            JobRequest(title="Resume test", duration_seconds=30, shots=3, fps=24), mock=True
        )

        original = FFmpeg.make_color_clip
        calls = {"n": 0}

        async def flaky(self, output, **kwargs):
            calls["n"] += 1
            if calls["n"] == 2:
                raise CommandError("simulated ffmpeg crash")
            return await original(self, output, **kwargs)

        monkeypatch.setattr(FFmpeg, "make_color_clip", flaky)
        failed = await runtime.pipeline.run(created.id)
        assert failed.status == JobState.FAILED
        assert "shot" in (failed.error or "")

        checkpoint_path = settings.jobs_work_dir / created.id / "checkpoint.json"
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        assert set(checkpoint["shots"]) == {"0", "2"}, "successful shots must be checkpointed"

        # second attempt: only the failed shot is rendered again
        counted = {"n": 0}

        async def counting(self, output, **kwargs):
            counted["n"] += 1
            return await original(self, output, **kwargs)

        monkeypatch.setattr(FFmpeg, "make_color_clip", counting)
        await runtime.jobs.update_status(created.id, JobState.QUEUED, message="retry")
        completed = await runtime.pipeline.run(created.id)
        assert completed.status == JobState.COMPLETED, completed.error
        assert counted["n"] == 1
    finally:
        await runtime.shutdown()
