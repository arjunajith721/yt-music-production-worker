#!/usr/bin/env python
"""ACE-Step 1.5 generation wrapper used by the worker.

The worker invokes this script (or ACE_STEP_COMMAND) with a stable CLI:

    python scripts/ace_step_generate.py \
        --prompt "..." --lyrics-file lyrics.txt --duration 90 \
        --output /data/work/jobs/<id>/music/music.wav \
        --language ml --genre "cinematic pop" --title "..." [--seed 42] [--model-id ...]

It uses the official ACE-Step 1.5 inference API
(https://github.com/ACE-Step/ACE-Step-1.5, docs/en/INFERENCE.md):

    dit_handler = AceStepHandler(); dit_handler.initialize_service(...)
    llm_handler = LLMHandler(); llm_handler.initialize(...)
    result = generate_music(dit_handler, llm_handler, params, config, save_dir=...)

The wrapper writes a JSON sidecar next to the output (``<output>.meta.json``)
with the model/variant, inference settings, sample rate, generation time and
peak VRAM, which the worker merges into the job metadata.

It never falls back to mock output: any failure exits non-zero and the job is
marked failed with the real error.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, NoReturn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ACE-Step 1.5 generation wrapper")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--lyrics-file", required=True)
    parser.add_argument("--duration", type=float, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--language", default="ml")
    parser.add_argument("--genre", default="")
    parser.add_argument("--title", default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--model-id", default=os.environ.get("ACE_STEP_MODEL_ID", ""))
    return parser.parse_args()


def fail(message: str, code: int = 3) -> NoReturn:
    print(f"[ace_step_generate] ERROR: {message}", file=sys.stderr)
    raise SystemExit(code)


def env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def env_int(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else None


def env_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else None


def sidecar_path(output: Path) -> Path:
    return output.with_suffix(output.suffix + ".meta.json")


def write_sidecar(output: Path, payload: dict[str, Any]) -> None:
    sidecar_path(output).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def gpu_metadata() -> dict[str, Any]:
    """Peak VRAM / device info, if torch is available. Never raises."""
    data: dict[str, Any] = {}
    try:
        import torch

        data["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            data["device"] = torch.cuda.get_device_name(0)
            data["peak_vram_allocated_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2))
            data["peak_vram_reserved_mb"] = round(torch.cuda.max_memory_reserved() / (1024**2))
    except Exception:
        pass
    return data


def acestep_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("ace-step")
    except Exception:
        return None


def ensure_checkpoint(checkpoint_dir: Path, config_path: str, model_id: str) -> None:
    """Make sure the DiT checkpoint is on disk (download only that variant)."""
    target = checkpoint_dir / config_path
    if target.is_dir() and any(target.iterdir()):
        return
    if not model_id:
        fail(
            f"ACE-Step DiT checkpoint {config_path!r} not found at {target}. Download it into "
            f"{checkpoint_dir} (see the README 'Model download' section) or set ACE_STEP_MODEL_ID "
            "to the Hugging Face repo of this variant so it is downloaded at runtime."
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        fail("huggingface_hub is required to download ACE-Step weights (pip install huggingface-hub)")
    print(f"[ace_step_generate] downloading DiT {model_id} into {target} (cached afterwards)")
    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=model_id, local_dir=str(target))


def check_shared_components(checkpoint_dir: Path, lm_model: str) -> None:
    missing = [name for name in ("vae", lm_model) if not (checkpoint_dir / name).exists()]
    if missing:
        fail(
            f"Missing shared ACE-Step components in {checkpoint_dir}: {', '.join(missing)}. "
            "Download the main bundle once with:\n"
            f"  huggingface-cli download ACE-Step/Ace-Step1.5 --local-dir {checkpoint_dir}"
        )


def convert_if_needed(source: Path, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    if source.suffix.lower() == output.suffix.lower():
        shutil.copyfile(source, output)
        return
    ffmpeg = os.environ.get("FFMPEG_BIN", "ffmpeg")
    try:
        subprocess.run(
            [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", str(source), str(output)],
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        fail(f"generated audio at {source} but could not convert it to {output}: {exc}")


def main() -> None:
    args = parse_args()
    try:
        import acestep  # noqa: F401
        from acestep.handler import AceStepHandler
        from acestep.inference import GenerationConfig, GenerationParams, generate_music
        from acestep.llm_inference import LLMHandler
    except ImportError as exc:
        fail(
            f"ACE-Step 1.5 is not installed in this environment ({exc}). Install it from "
            "https://github.com/ACE-Step/ACE-Step-1.5 (see README) or set ACE_STEP_COMMAND "
            "to your own generation command. Use MOCK_MODE=true to test without a GPU."
        )

    models_dir = Path(os.environ.get("MODELS_DIR", "data/models"))
    project_root = Path(os.environ.get("ACE_STEP_PROJECT_ROOT", models_dir / "ace-step"))
    checkpoint_dir = Path(os.environ.get("ACE_STEP_CHECKPOINT_DIR", project_root / "checkpoints"))

    device = os.environ.get("ACE_STEP_DEVICE", "cuda")
    config_path = os.environ.get("ACE_STEP_CONFIG", "acestep-v15-turbo")
    lm_model = os.environ.get("ACE_STEP_LM_MODEL", "acestep-5Hz-lm-0.6B")
    backend = os.environ.get("ACE_STEP_BACKEND", "vllm")
    offload = env_flag("ACE_STEP_OFFLOAD_TO_CPU")
    quantization = os.environ.get("ACE_STEP_QUANTIZATION", "")
    batch_size = env_int("ACE_STEP_BATCH_SIZE") or 1
    inference_steps = env_int("ACE_STEP_INFERENCE_STEPS")
    guidance_scale = env_float("ACE_STEP_GUIDANCE_SCALE")
    shift = env_float("ACE_STEP_SHIFT")

    ensure_checkpoint(checkpoint_dir, config_path, args.model_id)
    check_shared_components(checkpoint_dir, lm_model)

    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass

    print(
        f"[ace_step_generate] loading ACE-Step (device={device}, config={config_path}, lm={lm_model})",
        flush=True,
    )
    load_started = time.perf_counter()
    dit_handler = AceStepHandler()
    llm_handler = LLMHandler()
    try:
        dit_handler.initialize_service(
            project_root=str(project_root),
            config_path=config_path,
            device=device,
            offload_to_cpu=offload,
            **({"quantization": quantization} if quantization else {}),
        )
        llm_handler.initialize(
            checkpoint_dir=str(checkpoint_dir),
            lm_model_path=lm_model,
            backend=backend,
            device=device,
        )
    except TypeError as exc:
        fail(
            f"ACE-Step handler API mismatch ({exc}). Your ACE-Step version differs from the one "
            "supported by this wrapper; adjust scripts/ace_step_generate.py to the installed "
            "version (docs/en/INFERENCE.md in the ACE-Step repository)."
        )
    load_seconds = time.perf_counter() - load_started

    lyrics = Path(args.lyrics_file).read_text(encoding="utf-8").strip()
    extra_params: dict[str, Any] = {}
    if inference_steps is not None:
        extra_params["inference_steps"] = inference_steps
    if guidance_scale is not None:
        extra_params["guidance_scale"] = guidance_scale
    if shift is not None:
        extra_params["shift"] = shift
    try:
        params = GenerationParams(
            task_type="text2music",
            caption=args.prompt,
            lyrics=lyrics or "[Instrumental]",
            instrumental=not lyrics,
            vocal_language=args.language or "unknown",
            duration=float(args.duration),
            seed=args.seed if args.seed is not None else -1,
            thinking=True,
            **extra_params,
        )
    except TypeError as exc:
        fail(f"installed ACE-Step GenerationParams does not support {sorted(extra_params)}: {exc}")

    config = GenerationConfig(
        batch_size=batch_size,
        audio_format="wav",
        use_random_seed=args.seed is None,
        seeds=[args.seed] if args.seed is not None else None,
    )
    save_dir = Path(args.output).parent
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ace_step_generate] generating {args.duration:.0f}s of music", flush=True)
    generation_started = time.perf_counter()
    result = generate_music(dit_handler, llm_handler, params, config, save_dir=str(save_dir))
    generation_seconds = time.perf_counter() - generation_started
    if not result.success or not result.audios:
        fail(f"ACE-Step generation failed: {result.error or result.status_message}")

    audio = result.audios[0]
    audio_path = Path(audio["path"])
    if not audio_path.is_file():
        fail(f"ACE-Step reported success but the audio file is missing: {audio_path}")
    output = Path(args.output)
    convert_if_needed(audio_path, output)

    metadata: dict[str, Any] = {
        "backend": "ace-step",
        "config_path": config_path,
        "lm_model": lm_model,
        "model_id": args.model_id or None,
        "backend_type": backend,
        "device": device,
        "offload_to_cpu": offload,
        "quantization": quantization or None,
        "batch_size": batch_size,
        "inference_steps": inference_steps,
        "guidance_scale": guidance_scale,
        "shift": shift,
        "duration_seconds": args.duration,
        "seed": args.seed,
        "sample_rate": int(audio.get("sample_rate") or 48000),
        "model_load_seconds": round(load_seconds, 2),
        "generation_seconds": round(generation_seconds, 2),
        "ace_step_version": acestep_version(),
        **gpu_metadata(),
    }
    write_sidecar(output, metadata)
    print(
        f"[ace_step_generate] wrote {output} in {generation_seconds:.1f}s "
        f"(load {load_seconds:.1f}s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
