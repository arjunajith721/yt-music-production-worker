import json
import shutil

from app.runtime import Runtime
from app.schemas import JobRequest, JobState


def _request(**overrides) -> JobRequest:
    payload = {
        "title": "Mock video",
        "genre": "cinematic pop",
        "language": "ml",
        "duration_seconds": 30,
        "generate_lyrics": True,
        "shots": 2,
        "fps": 24,
        "resolution": "1080p",
    }
    payload.update(overrides)
    return JobRequest(**payload)


async def test_mock_pipeline_end_to_end(settings):
    runtime = Runtime(settings)
    await runtime.startup(role="api")
    try:
        created = await runtime.jobs.create(_request(), mock=True)
        record = await runtime.pipeline.run(created.id)

        assert record.status == JobState.COMPLETED, record.error
        names = {artifact.name for artifact in record.artifacts}
        assert {"metadata.json", "music.wav"} <= names
        assert "final.mp4" in names or "final.manifest.json" in names
        assert all(artifact.mock for artifact in record.artifacts), "mock artifacts must be marked"
        assert all(artifact.sha256 and len(artifact.sha256) == 64 for artifact in record.artifacts)

        # metadata is honest about mock output
        metadata_artifact = next(a for a in record.artifacts if a.name == "metadata.json")
        metadata_path = runtime.storage.local_path(metadata_artifact.key)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        assert metadata["mock"] is True
        assert metadata["note"]

        # the generated music is a real, playable WAV
        music_artifact = next(a for a in record.artifacts if a.name == "music.wav")
        music_path = runtime.storage.local_path(music_artifact.key)
        assert music_path.read_bytes()[:4] == b"RIFF"

        # generation metadata includes hashes and is honest about mock output
        assert "music_meta.json" in names
        meta_artifact = next(a for a in record.artifacts if a.name == "music_meta.json")
        music_meta = json.loads(runtime.storage.local_path(meta_artifact.key).read_text(encoding="utf-8"))
        assert music_meta["mock"] is True
        assert music_meta["wav_sha256"] and music_meta["prompt"]
        if shutil.which("ffmpeg"):
            assert "music.mp3" in names
            assert music_meta["mp3_sha256"]

        # checkpoints capture every completed stage
        checkpoint_path = settings.jobs_work_dir / created.id / "checkpoint.json"
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        assert {"download", "music", "scene", "render", "assemble"} <= set(checkpoint["stages"])
        assert checkpoint["shots"], "rendered shots must be checkpointed"
    finally:
        await runtime.shutdown()


async def test_completed_job_is_not_rerun(settings):
    runtime = Runtime(settings)
    await runtime.startup(role="api")
    try:
        created = await runtime.jobs.create(_request(), mock=True)
        first = await runtime.pipeline.run(created.id)
        assert first.status == JobState.COMPLETED
        updated_before = first.updated_at
        second = await runtime.pipeline.run(created.id)
        assert second.status == JobState.COMPLETED
        assert second.updated_at == updated_before
    finally:
        await runtime.shutdown()


async def test_subtitles_artifact_when_lyrics_present(settings):
    runtime = Runtime(settings)
    await runtime.startup(role="api")
    try:
        created = await runtime.jobs.create(
            _request(lyrics="ഒന്ന്\nരണ്ട്\nമൂന്ന്", generate_lyrics=False), mock=True
        )
        record = await runtime.pipeline.run(created.id)
        assert record.status == JobState.COMPLETED, record.error
        names = {artifact.name for artifact in record.artifacts}
        assert "lyrics.srt" in names
        srt_artifact = next(a for a in record.artifacts if a.name == "lyrics.srt")
        srt = runtime.storage.local_path(srt_artifact.key).read_text(encoding="utf-8")
        assert "ഒന്ന്" in srt and "-->" in srt
    finally:
        await runtime.shutdown()
