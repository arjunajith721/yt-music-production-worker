"""Tests for the storage smoke-test helper (upload, verify, cleanup)."""

from pathlib import Path

import pytest

from app.storage_smoke import PROBE_PREFIX, redact_secrets, run_storage_smoke_test


class FakeStorage:
    backend = "fake"

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []
        self.corrupt = False
        self.fail_upload = False
        self.fail_delete = False

    def put_file(self, key: str, source: Path) -> str:
        if self.fail_upload:
            raise OSError("upload boom")
        self.objects[key] = Path(source).read_bytes()
        return key

    def get_file(self, key: str, destination: Path) -> Path:
        data = self.objects[key]
        if self.corrupt:
            data += b"corrupted"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        return destination

    def exists(self, key: str) -> bool:
        return key in self.objects

    def delete(self, key: str) -> None:
        if self.fail_delete:
            raise OSError("delete boom")
        self.deleted.append(key)
        self.objects.pop(key, None)

    def presigned_url(self, key: str, expires_seconds: int = 3600) -> str | None:
        return None


def test_smoke_upload_download_delete_succeeds():
    storage = FakeStorage()
    result = run_storage_smoke_test(storage, payload=b"hello-r2")
    assert result.ok
    assert result.uploaded and result.verified and result.deleted
    assert result.size_bytes == 8
    assert result.key.startswith(f"{PROBE_PREFIX}/")
    assert storage.objects == {}
    assert storage.deleted == [result.key]


def test_smoke_detects_corruption_and_still_cleans_up():
    storage = FakeStorage()
    storage.corrupt = True
    result = run_storage_smoke_test(storage, payload=b"data")
    assert result.uploaded
    assert not result.verified
    assert result.deleted
    assert not result.ok
    assert storage.objects == {}


def test_smoke_cleans_up_when_download_fails():
    class FailingDownload(FakeStorage):
        def get_file(self, key, destination):
            raise OSError("download boom")

    storage = FailingDownload()
    with pytest.raises(OSError, match="download boom"):
        run_storage_smoke_test(storage)
    assert storage.objects == {}
    assert storage.deleted


def test_smoke_upload_failure_does_not_delete():
    storage = FakeStorage()
    storage.fail_upload = True
    with pytest.raises(OSError, match="upload boom"):
        run_storage_smoke_test(storage)
    assert storage.deleted == []


def test_smoke_reports_delete_failure_without_masking_verification():
    storage = FakeStorage()
    storage.fail_delete = True
    result = run_storage_smoke_test(storage)
    assert result.uploaded and result.verified
    assert not result.deleted
    assert result.cleanup_error and "delete boom" in result.cleanup_error
    assert not result.ok


def test_probe_keys_are_unique():
    storage = FakeStorage()
    assert run_storage_smoke_test(storage).key != run_storage_smoke_test(storage).key


def test_redact_secrets():
    text = "failed with key AKIAEXAMPLE and secret supersecretvalue"
    redacted = redact_secrets(text, ["AKIAEXAMPLE", "supersecretvalue"])
    assert "AKIAEXAMPLE" not in redacted
    assert "supersecretvalue" not in redacted
    assert redacted.count("***") == 2
