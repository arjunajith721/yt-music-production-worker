"""Tests for the S3-compatible (Cloudflare R2) storage backend.

A fake boto3 client stands in for R2: no network, no credentials.
"""

import json
from pathlib import Path

import pytest
from botocore.exceptions import ClientError

from app.pipeline import stages as stages_module
from app.pipeline.base import StageContext
from app.pipeline.checkpoint import Checkpoint
from app.pipeline.stages import ScenePrepStage
from app.runtime import Runtime
from app.schemas import JobRequest, JobState
from app.storage import S3ObjectStorage, UnsafePathError, create_storage
from app.storage_smoke import run_storage_smoke_test

from .conftest import make_settings


class FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.calls: list[tuple] = []

    def upload_file(self, filename, bucket, key):
        self.calls.append(("upload_file", bucket, key))
        self.objects[key] = Path(filename).read_bytes()

    def download_file(self, bucket, key, filename):
        self.calls.append(("download_file", bucket, key))
        if key not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "GetObject")
        Path(filename).parent.mkdir(parents=True, exist_ok=True)
        Path(filename).write_bytes(self.objects[key])

    def head_object(self, Bucket, Key):
        self.calls.append(("head_object", Bucket, Key))
        if Key not in self.objects:
            raise ClientError({"Error": {"Code": "404", "Message": "Not Found"}}, "HeadObject")
        return {}

    def delete_object(self, Bucket, Key):
        self.calls.append(("delete_object", Bucket, Key))
        self.objects.pop(Key, None)

    def generate_presigned_url(self, operation, Params, ExpiresIn):
        self.calls.append(("presign", operation, Params["Key"], ExpiresIn))
        return f"https://r2.example/{Params['Bucket']}/{Params['Key']}?expires={ExpiresIn}"


@pytest.fixture
def fake_s3(monkeypatch):
    import boto3

    fake = FakeS3Client()
    fake.client_kwargs = {}

    def fake_client(service, **kwargs):
        fake.client_kwargs.update(kwargs)
        return fake

    monkeypatch.setattr(boto3, "client", fake_client)
    return fake


def r2_settings(tmp_path: Path):
    return make_settings(
        tmp_path,
        storage_backend="s3",
        s3_bucket="yt-music",
        s3_endpoint_url="https://account123.r2.cloudflarestorage.com/",
        s3_region="auto",
        s3_access_key_id="key-id",
        s3_secret_access_key="secret",
    )


def test_r2_client_configuration(fake_s3, tmp_path):
    storage = S3ObjectStorage(r2_settings(tmp_path))
    assert fake_s3.client_kwargs["endpoint_url"] == "https://account123.r2.cloudflarestorage.com"
    assert fake_s3.client_kwargs["region_name"] == "auto"
    assert fake_s3.client_kwargs["aws_access_key_id"] == "key-id"
    assert storage.bucket == "yt-music"


def test_s3_roundtrip(fake_s3, tmp_path):
    storage = S3ObjectStorage(r2_settings(tmp_path))
    source = tmp_path / "music.wav"
    source.write_bytes(b"RIFFdata")
    key = "jobs/abc/artifacts/music.wav"

    assert storage.put_file(key, source) == key
    assert storage.exists(key)
    destination = tmp_path / "out" / "music.wav"
    storage.get_file(key, destination)
    assert destination.read_bytes() == b"RIFFdata"

    url = storage.presigned_url(key, expires_seconds=60)
    assert url and "expires=60" in url

    storage.delete(key)
    assert not storage.exists(key)


def test_s3_rejects_unsafe_keys(fake_s3, tmp_path):
    storage = S3ObjectStorage(r2_settings(tmp_path))
    source = tmp_path / "x.bin"
    source.write_bytes(b"x")
    with pytest.raises(UnsafePathError):
        storage.put_file("../escape.bin", source)


def test_smoke_test_against_s3_backend(fake_s3, tmp_path):
    storage = S3ObjectStorage(r2_settings(tmp_path))
    result = run_storage_smoke_test(storage, payload=b"r2-probe")
    assert result.ok
    assert result.uploaded and result.verified and result.deleted
    assert fake_s3.objects == {}, "the probe object must be deleted"


def test_local_storage_is_still_the_default(tmp_path):
    assert create_storage(make_settings(tmp_path)).backend == "local"


async def test_pipeline_persists_work_and_artifacts_to_s3(fake_s3, tmp_path):
    runtime = Runtime(r2_settings(tmp_path))
    await runtime.startup(role="api")
    try:
        created = await runtime.jobs.create(
            JobRequest(title="R2 pipeline", duration_seconds=30, shots=1, fps=24), mock=True
        )
        record = await runtime.pipeline.run(created.id)
        assert record.status == JobState.COMPLETED, record.error

        prefix = f"jobs/{created.id}"
        keys = set(fake_s3.objects)
        assert f"{prefix}/checkpoint.json" in keys
        assert f"{prefix}/work/music.wav" in keys
        assert f"{prefix}/work/scene.json" in keys
        assert f"{prefix}/work/shots/shot_0000.mp4" in keys
        assert f"{prefix}/artifacts/metadata.json" in keys
        assert f"{prefix}/artifacts/music.wav" in keys
        # With FFmpeg the finished video and thumbnail are published as well.
        assert f"{prefix}/artifacts/final.mp4" in keys or f"{prefix}/artifacts/final.manifest.json" in keys
    finally:
        await runtime.shutdown()


async def test_blender_project_persists_and_restores_from_s3(fake_s3, tmp_path):
    runtime = Runtime(r2_settings(tmp_path))
    await runtime.startup(role="api")
    try:
        record = await runtime.jobs.create(JobRequest(title="Blend", duration_seconds=30), mock=True)
        workdir = runtime.settings.jobs_work_dir / record.id
        workdir.mkdir(parents=True, exist_ok=True)
        ctx = StageContext(
            record=record,
            settings=runtime.settings,
            storage=runtime.storage,
            gpu=runtime.gpu,
            jobs=runtime.jobs,
            workdir=workdir,
            checkpoint=Checkpoint(job_id=record.id),
            mock=True,
        )
        blend = workdir / "scene" / "scene.blend"
        blend.parent.mkdir(parents=True, exist_ok=True)
        blend.write_bytes(b"BLENDER-PROJECT")
        await ctx.persist("scene.blend", blend)
        assert f"jobs/{record.id}/work/scene.blend" in fake_s3.objects

        # simulate a fresh container: local file gone, checkpoint still there
        blend.unlink()
        restored = await ctx.ensure_local("scene.blend", blend)
        assert restored is not None
        assert blend.read_bytes() == b"BLENDER-PROJECT"
    finally:
        await runtime.shutdown()


async def test_scene_stage_uploads_blender_project_to_s3(fake_s3, tmp_path, monkeypatch):
    runtime = Runtime(r2_settings(tmp_path))
    await runtime.startup(role="api")
    try:
        record = await runtime.jobs.create(
            JobRequest(title="Blend stage", duration_seconds=30, shots=1), mock=False
        )
        workdir = runtime.settings.jobs_work_dir / record.id
        workdir.mkdir(parents=True, exist_ok=True)
        # prerequisites normally produced by the music stage
        (workdir / "music_meta.json").write_text(json.dumps({"duration_seconds": 30.0}), encoding="utf-8")
        (workdir / "lyrics.txt").write_text("line one\nline two", encoding="utf-8")
        ctx = StageContext(
            record=record,
            settings=runtime.settings,
            storage=runtime.storage,
            gpu=runtime.gpu,
            jobs=runtime.jobs,
            workdir=workdir,
            checkpoint=Checkpoint(job_id=record.id),
            mock=False,
        )

        class StubBlenderRunner:
            def __init__(self, settings):
                self.settings = settings

            async def build_scene(self, manifest, output, log_path, timeout):
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_bytes(b"BLENDER-SCENE")
                return output

        monkeypatch.setattr(stages_module, "BlenderRunner", StubBlenderRunner)
        await ScenePrepStage().run(ctx)

        prefix = f"jobs/{record.id}/work"
        assert f"{prefix}/scene.json" in fake_s3.objects
        assert f"{prefix}/scene.blend" in fake_s3.objects
    finally:
        await runtime.shutdown()
