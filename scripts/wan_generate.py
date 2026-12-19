#!/usr/bin/env python
"""Wan 2.2 text-to-video wrapper used by the worker for optional AI clips.

Stable worker CLI:

    python scripts/wan_generate.py \
        --prompt "..." --duration 5 --width 1920 --height 1080 --fps 30 \
        --output /data/work/jobs/<id>/wan/intro.mp4 [--seed 42] [--model-id ...] [--image ref.png]

Implemented with Hugging Face diffusers (``DiffusionPipeline`` auto-detects
the Wan pipeline class from the checkpoint). Weights are downloaded at
runtime into the HF cache under MODELS_DIR and reused across jobs.

If diffusers / the checkpoint are unavailable the script exits non-zero with
a clear message; the worker then fails the job instead of pretending a clip
was generated.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import NoReturn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wan 2.2 video generation wrapper")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--duration", type=float, default=5.0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--image", default=None)
    parser.add_argument("--model-id", default=os.environ.get("WAN_MODEL_ID", ""))
    return parser.parse_args()


def fail(message: str, code: int = 3) -> NoReturn:
    print(f"[wan_generate] ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def main() -> None:
    args = parse_args()
    if not args.model_id:
        fail("WAN_MODEL_ID is not set (or pass --model-id) - cannot locate the Wan 2.2 checkpoint")
    try:
        import torch
        from diffusers import DiffusionPipeline
        from diffusers.utils import export_to_video
    except ImportError as exc:
        fail(
            f"Wan 2.2 dependencies are missing ({exc}). Install requirements-gpu.txt "
            "(torch + diffusers) or set WAN_COMMAND to your own generator. "
            "Use MOCK_MODE=true to test without a GPU."
        )

    if not torch.cuda.is_available():
        fail("CUDA is not available - Wan 2.2 requires a GPU (use MOCK_MODE=true for testing)")

    # Keep Wan's resolution on the model-friendly multiples of 16.
    width = max(256, (args.width // 16) * 16)
    height = max(256, (args.height // 16) * 16)
    frames = max(9, round(args.duration * args.fps) + 1)

    print(f"[wan_generate] loading {args.model_id}")
    try:
        pipe = DiffusionPipeline.from_pretrained(
            args.model_id,
            torch_dtype=torch.bfloat16,
            cache_dir=os.environ.get("HF_HOME"),
        )
    except Exception as exc:
        fail(f"could not load Wan checkpoint {args.model_id!r}: {exc}")
    try:
        pipe.enable_model_cpu_offload()
    except Exception:
        pipe.to("cuda")

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device="cuda").manual_seed(args.seed)

    kwargs = {
        "prompt": args.prompt,
        "height": height,
        "width": width,
        "num_frames": frames,
        "guidance_scale": 5.0,
        "generator": generator,
    }
    print(f"[wan_generate] generating {frames} frames at {width}x{height}")
    try:
        try:
            result = pipe(**kwargs)
        except TypeError:
            # Some Wan pipelines do not accept num_frames/height/width.
            kwargs.pop("num_frames", None)
            result = pipe(**kwargs)
    except Exception as exc:
        fail(f"Wan generation failed: {exc}")

    frames_out = getattr(result, "frames", None) or getattr(result, "videos", None)
    if not frames_out:
        fail("Wan pipeline returned no frames")
    clip = frames_out[0]
    if isinstance(clip, list) and clip and isinstance(clip[0], list):
        clip = clip[0]  # [batch][frames]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(clip, str(output), fps=args.fps)
    if not output.is_file():
        fail(f"export produced no file at {output}")
    print(f"[wan_generate] wrote {output}")


if __name__ == "__main__":
    main()
