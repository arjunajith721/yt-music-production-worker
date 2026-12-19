"""Safe object-storage connectivity smoke test.

Uploads a tiny random probe object, downloads it again, verifies the content
hash and always deletes the probe. It is intentionally *not* wired into the
HTTP API: it is a CLI / operational tool (``scripts/r2_smoke.py``) so there is
no public unauthenticated storage-test endpoint.

The helper never receives or logs credentials - it only talks to an
``ObjectStorage`` instance. The CLI redacts configured secrets from errors.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from .storage import ObjectStorage

PROBE_PREFIX = "smoke-tests"


@dataclass(frozen=True)
class StorageSmokeResult:
    key: str
    size_bytes: int
    sha256: str
    uploaded: bool
    verified: bool
    deleted: bool
    cleanup_error: str | None = None

    @property
    def ok(self) -> bool:
        return self.uploaded and self.verified and self.deleted

    def as_dict(self) -> dict:
        return asdict(self) | {"ok": self.ok}


def redact_secrets(text: str, secrets: list[str]) -> str:
    """Replace credential values in a message before it is logged or printed."""
    for secret in secrets:
        if secret and len(secret) >= 4:
            text = text.replace(secret, "***")
    return text


def run_storage_smoke_test(
    storage: ObjectStorage,
    *,
    prefix: str = PROBE_PREFIX,
    payload: bytes | None = None,
) -> StorageSmokeResult:
    """Upload, verify and delete one small probe object.

    Raises only if the upload or download itself fails; a content mismatch is
    reported through ``verified=False``. The probe is deleted in every case
    where an upload may have happened.
    """
    payload = payload if payload is not None else os.urandom(256)
    digest = hashlib.sha256(payload).hexdigest()
    key = f"{prefix}/{uuid.uuid4().hex}/probe.bin"

    uploaded = False
    verified = False
    deleted = False
    cleanup_error: str | None = None

    workdir = Path(tempfile.mkdtemp(prefix="r2-smoke-"))
    try:
        source = workdir / "probe.bin"
        source.write_bytes(payload)
        storage.put_file(key, source)
        uploaded = True

        downloaded = workdir / "downloaded.bin"
        storage.get_file(key, downloaded)
        verified = hashlib.sha256(downloaded.read_bytes()).hexdigest() == digest
    finally:
        if uploaded:
            try:
                storage.delete(key)
                deleted = not storage.exists(key)
            except Exception as exc:  # report cleanup failure, don't mask it
                cleanup_error = f"{type(exc).__name__}: {exc}"
        shutil.rmtree(workdir, ignore_errors=True)

    return StorageSmokeResult(
        key=key,
        size_bytes=len(payload),
        sha256=digest,
        uploaded=uploaded,
        verified=verified,
        deleted=deleted,
        cleanup_error=cleanup_error,
    )
