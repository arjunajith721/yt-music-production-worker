#!/usr/bin/env python
"""R2 / S3 connectivity smoke test.

Reads the same environment variables as the worker (STORAGE_BACKEND, S3_*),
uploads a tiny random probe object, downloads it, verifies the SHA-256 and
deletes it again. It never prints access keys or secret keys.

Usage (inside the container or locally with the env configured):

    python scripts/r2_smoke.py

Exit codes: 0 = upload, verification and deletion succeeded; 1 = failed;
2 = storage backend is not configured as s3.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings
from app.storage import create_storage
from app.storage_smoke import redact_secrets, run_storage_smoke_test


def main() -> int:
    # Keep botocore/boto3 debug logging (signed requests, headers) out of the
    # output: the smoke test must never leak credentials.
    logging.getLogger("botocore").setLevel(logging.WARNING)
    logging.getLogger("boto3").setLevel(logging.WARNING)

    settings = Settings()
    if settings.storage_backend != "s3":
        print(
            "Storage backend is not s3 - set STORAGE_BACKEND=s3 and the S3_* variables "
            "(see .env.example / README). The local backend needs no smoke test.",
            file=sys.stderr,
        )
        return 2

    sensitive = [settings.s3_access_key_id, settings.s3_secret_access_key]
    try:
        storage = create_storage(settings)
        result = run_storage_smoke_test(storage)
    except Exception as exc:
        message = redact_secrets(f"{type(exc).__name__}: {exc}", sensitive)
        print(f"R2 smoke test FAILED: {message}", file=sys.stderr)
        return 1

    print(json.dumps(result.as_dict(), indent=2))
    if result.cleanup_error:
        print(f"cleanup error: {redact_secrets(result.cleanup_error, sensitive)}", file=sys.stderr)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
