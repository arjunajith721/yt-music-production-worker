#!/usr/bin/env python
"""Download model weights at runtime into persistent storage.

Weights are deliberately NOT part of the Docker image: they are cached under
MODELS_DIR (mount it on a persistent volume) and reused by later jobs.

Usage:
    python scripts/download_models.py --model all --yes
    python scripts/download_models.py --model music --model-id <hf-repo>

Every model has its own license. Read it before downloading, and only enable
monetized generation once commercial use is verified (see README).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import Settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download model weights into the persistent cache")
    parser.add_argument("--model", choices=["music", "video", "all"], action="append", default=None)
    parser.add_argument("--model-id", default=None, help="Override the Hugging Face repo id")
    parser.add_argument("--yes", action="store_true", help="Confirm you have reviewed the model licenses")
    parser.add_argument("--allow-pattern", action="append", default=None, help="Only download matching files")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    settings = Settings()
    if not args.yes:
        print(
            "Refusing to download model weights without --yes.\n"
            "Check each model's license and commercial-use terms first "
            "(MODEL_LICENSES_ACCEPTED / COMMERCIAL_USE_ALLOWED gate monetized jobs).",
            file=sys.stderr,
        )
        raise SystemExit(2)
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("huggingface-hub is not installed (pip install -r requirements-gpu.txt)", file=sys.stderr)
        raise SystemExit(3) from None

    targets = args.model or ["all"]
    wanted: list[tuple[str, str]] = []
    if "all" in targets or "music" in targets:
        wanted.append(("music", args.model_id or settings.ace_step_model_id))
    if "all" in targets or "video" in targets:
        wanted.append(("video", args.model_id or settings.wan_model_id))

    cache_dir = settings.effective_models_dir / "huggingface"
    cache_dir.mkdir(parents=True, exist_ok=True)
    for kind, model_id in wanted:
        if not model_id:
            print(
                f"[{kind}] no model id configured - set ACE_STEP_MODEL_ID / WAN_MODEL_ID or --model-id",
                file=sys.stderr,
            )
            raise SystemExit(2)
        print(f"[{kind}] downloading {model_id} -> {cache_dir}")
        path = snapshot_download(
            repo_id=model_id,
            cache_dir=str(cache_dir),
            allow_patterns=args.allow_pattern,
        )
        print(f"[{kind}] cached at {path}")
    print("done. Set HF_HOME to the cache dir shown above when running the worker.")


if __name__ == "__main__":
    main()
