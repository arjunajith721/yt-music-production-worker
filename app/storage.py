"""Object storage for job assets, checkpoints and finished artifacts.

Two backends are provided:

* ``local`` - files under ``$DATA_DIR/objects`` (works with a mounted
  persistent volume on SaladCloud).
* ``s3`` - any S3-compatible object store (AWS S3, MinIO, Cloudflare R2,
  SaladCloud object storage, ...).

All keys are validated before touching the filesystem, so a malicious job or
asset name can never escape the storage root.
"""

from __future__ import annotations

import re
import shutil
import unicodedata
from abc import ABC, abstractmethod
from pathlib import Path

from .config import Settings
from .logging_setup import get_logger

logger = get_logger(__name__)

_KEY_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]*$")
_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


class UnsafePathError(ValueError):
    """Raised when a user supplied path or key could escape its root."""


def sanitize_filename(name: str, fallback: str = "asset") -> str:
    """Return a safe, plain file name (no directories, no traversal)."""
    name = unicodedata.normalize("NFKC", name or "")
    name = name.replace("\\", "/").split("/")[-1].strip()
    name = re.sub(r"[^A-Za-z0-9._-]", "_", name)
    name = name.strip(" .")
    if not name or name in {".", ".."}:
        name = fallback
    stem = name.split(".")[0].upper()
    if stem in _WINDOWS_RESERVED:
        name = f"_{name}"
    return name[:120]


def validate_key(key: str) -> str:
    """Validate an object-storage key (POSIX style, relative, no traversal)."""
    if not key or "\\" in key or key.startswith("/"):
        raise UnsafePathError(f"invalid storage key: {key!r}")
    parts = key.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise UnsafePathError(f"invalid storage key: {key!r}")
    if not _KEY_RE.match(key):
        raise UnsafePathError(f"invalid storage key: {key!r}")
    return key


def safe_join(base: Path, *parts: str) -> Path:
    """Join ``parts`` onto ``base`` ensuring the result stays inside it."""
    base = base.resolve()
    candidate = base
    for part in parts:
        if not part:
            continue
        path = Path(part)
        if path.is_absolute() or path.drive or ".." in path.parts:
            raise UnsafePathError(f"unsafe path component: {part!r}")
        candidate = candidate / path
    resolved = candidate.resolve()
    if resolved != base and base not in resolved.parents:
        raise UnsafePathError(f"path escapes base directory: {resolved}")
    return resolved


class ObjectStorage(ABC):
    backend: str = "abstract"

    @abstractmethod
    def put_file(self, key: str, source: Path) -> str: ...

    @abstractmethod
    def get_file(self, key: str, destination: Path) -> Path: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def presigned_url(self, key: str, expires_seconds: int = 3600) -> str | None: ...


class LocalObjectStorage(ObjectStorage):
    backend = "local"

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        validate_key(key)
        path = safe_join(self.root, *key.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def put_file(self, key: str, source: Path) -> str:
        destination = self._path(key)
        tmp = destination.with_suffix(destination.suffix + ".tmp")
        shutil.copyfile(source, tmp)
        tmp.replace(destination)
        return key

    def get_file(self, key: str, destination: Path) -> Path:
        source = self._path(key)
        if not source.is_file():
            raise FileNotFoundError(f"object not found: {key}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        return destination

    def exists(self, key: str) -> bool:
        try:
            return self._path(key).is_file()
        except UnsafePathError:
            return False

    def delete(self, key: str) -> None:
        try:
            self._path(key).unlink(missing_ok=True)
        except UnsafePathError:
            logger.warning("refusing to delete unsafe key", extra={"key": key})

    def local_path(self, key: str) -> Path:
        """Absolute path for serving a local object through the API."""
        return self._path(key)

    def presigned_url(self, key: str, expires_seconds: int = 3600) -> str | None:
        return None


class S3ObjectStorage(ObjectStorage):
    backend = "s3"

    def __init__(self, settings: Settings) -> None:
        import boto3  # imported lazily: only needed for this backend
        from botocore.config import Config as BotoConfig

        self.bucket = settings.s3_bucket
        self.endpoint_url = settings.s3_endpoint_url.rstrip("/") or None
        self.region = settings.s3_region or None
        self._client = boto3.client(
            "s3",
            endpoint_url=self.endpoint_url,
            region_name=self.region,
            aws_access_key_id=settings.s3_access_key_id or None,
            aws_secret_access_key=settings.s3_secret_access_key or None,
            config=BotoConfig(
                signature_version="s3v4",
                retries={"max_attempts": 5, "mode": "standard"},
                connect_timeout=10,
                read_timeout=120,
            ),
        )
        logger.info(
            "S3-compatible object storage configured",
            extra={"bucket": self.bucket, "endpoint": self.endpoint_url or "aws-s3", "region": self.region},
        )

    def put_file(self, key: str, source: Path) -> str:
        validate_key(key)
        self._client.upload_file(str(source), self.bucket, key)
        return key

    def get_file(self, key: str, destination: Path) -> Path:
        validate_key(key)
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.bucket, key, str(destination))
        return destination

    def exists(self, key: str) -> bool:
        from botocore.exceptions import ClientError

        try:
            self._client.head_object(Bucket=self.bucket, Key=validate_key(key))
            return True
        except ClientError:
            return False

    def delete(self, key: str) -> None:
        self._client.delete_object(Bucket=self.bucket, Key=validate_key(key))

    def presigned_url(self, key: str, expires_seconds: int = 3600) -> str | None:
        try:
            return self._client.generate_presigned_url(
                "get_object",
                Params={"Bucket": self.bucket, "Key": validate_key(key)},
                ExpiresIn=expires_seconds,
            )
        except Exception:  # pragma: no cover - depends on credentials / endpoint
            logger.exception("failed to presign artifact url")
            return None


def create_storage(settings: Settings) -> ObjectStorage:
    if settings.storage_backend == "s3":
        return S3ObjectStorage(settings)
    return LocalObjectStorage(settings.objects_dir)
