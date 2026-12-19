
import pytest

from app.storage import (
    LocalObjectStorage,
    UnsafePathError,
    safe_join,
    sanitize_filename,
    validate_key,
)


def test_safe_join_accepts_nested(tmp_path):
    joined = safe_join(tmp_path, "a", "b", "c.txt")
    assert joined == (tmp_path / "a" / "b" / "c.txt").resolve()


@pytest.mark.parametrize("bad", ["..", "../x", "a/../../x", "/etc/passwd"])
def test_safe_join_rejects_escapes(tmp_path, bad):
    with pytest.raises(UnsafePathError):
        safe_join(tmp_path, bad)


def test_safe_join_rejects_absolute_path(tmp_path):
    with pytest.raises(UnsafePathError):
        safe_join(tmp_path, str(tmp_path.parent / "escape.txt"))


@pytest.mark.parametrize("key", ["", "../x", "/x", "a//b", "a/../b", "a\\b", "a b"])
def test_validate_key_rejects(key):
    with pytest.raises(UnsafePathError):
        validate_key(key)


def test_validate_key_accepts():
    assert validate_key("jobs/abc/work/music.wav") == "jobs/abc/work/music.wav"


def test_sanitize_filename():
    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert sanitize_filename("CON.txt") == "_CON.txt"
    assert sanitize_filename("") == "asset"
    assert sanitize_filename("..") == "asset"
    assert "/" not in sanitize_filename("a/b/c.mp4")
    assert "\\" not in sanitize_filename("a\\b\\c.mp4")


def test_local_storage_roundtrip(tmp_path):
    storage = LocalObjectStorage(tmp_path / "objects")
    source = tmp_path / "source.bin"
    source.write_bytes(b"hello world" * 100)
    key = "jobs/abc/artifacts/source.bin"
    storage.put_file(key, source)
    assert storage.exists(key)
    destination = tmp_path / "restored.bin"
    storage.get_file(key, destination)
    assert destination.read_bytes() == source.read_bytes()
    storage.delete(key)
    assert not storage.exists(key)
    assert storage.presigned_url(key) is None


def test_local_storage_rejects_traversal(tmp_path):
    storage = LocalObjectStorage(tmp_path / "objects")
    source = tmp_path / "x.bin"
    source.write_bytes(b"x")
    with pytest.raises(UnsafePathError):
        storage.put_file("../escape.bin", source)
    with pytest.raises(UnsafePathError):
        storage.get_file("../../etc/passwd", tmp_path / "out.bin")
