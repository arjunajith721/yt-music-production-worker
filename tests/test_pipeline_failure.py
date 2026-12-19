from app.runtime import Runtime
from app.schemas import JobRequest, JobState


async def test_music_stage_fails_without_model(tmp_path):
    from .conftest import make_settings

    settings = make_settings(tmp_path, mock_mode=False, stage_max_attempts=1)
    runtime = Runtime(settings)
    await runtime.startup(role="api")
    try:
        created = await runtime.jobs.create(
            JobRequest(title="No model", duration_seconds=30, shots=1), mock=False
        )
        record = await runtime.pipeline.run(created.id)
        assert record.status == JobState.FAILED
        assert record.error and "ACE-Step" in record.error
        assert record.artifacts == [], "a failed job must not publish fake artifacts"
        assert record.attempts == 1
    finally:
        await runtime.shutdown()


async def test_unexpected_crash_is_recorded(tmp_path, monkeypatch):
    from app.pipeline.base import Stage, StageContext
    from app.pipeline.orchestrator import MusicVideoPipeline

    from .conftest import make_settings

    class ExplodingStage(Stage):
        name = "explode"
        status = JobState.RENDERING

        async def run(self, ctx: StageContext) -> None:
            raise RuntimeError("boom")

    settings = make_settings(tmp_path, stage_max_attempts=1)
    runtime = Runtime(settings)
    runtime.pipeline = MusicVideoPipeline(
        settings, runtime.storage, runtime.gpu, runtime.jobs, stages=[ExplodingStage()]
    )
    await runtime.startup(role="api")
    try:
        created = await runtime.jobs.create(JobRequest(title="Crash", duration_seconds=30), mock=True)
        record = await runtime.pipeline.run(created.id)
        assert record.status == JobState.FAILED
        assert "RuntimeError" in (record.error or "")
        assert "boom" in (record.error or "")
    finally:
        await runtime.shutdown()
