#!/usr/bin/env python
"""ACE-Step 1.5 generation wrapper used by the worker.

The worker invokes this script (or ACE_STEP_COMMAND) with a stable CLI:

    python scripts/ace_step_generate.py \
        --prompt "..." --lyrics-file lyrics.txt --duration 90 \
        --output /data/work/jobs/<id>/music/music.wav \
        --language ml --genre "cinematic pop" --title "..." [--seed 42] [--model-id ...]

It uses the public ACE-Step 1.5 inference API
(https://github.com/ACE-Music/ACE-Step-1.5):

    dit_handler = AceStepHandler(); dit_handler.initialize_service(...)
    llm_handler = LLMHandler(); llm_handler.initialize(...)
    result = generate_music(dit_handler, llm_handler, params, config, save_dir=...)

The exact handler constructor options differ between ACE-Step releases; the
environment variables below cover the common ones. If the installed package
does not match, the script exits non-zero with a clear message - the worker
then marks the job failed instead of pretending music was generated.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NoReturn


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


def ensure_model_dir(project_root: Path, model_id: str) -> None:
    if project_root.exists() and any(project_root.iterdir()):
        return
    if not model_id:
        fail(
            f"ACE-Step project/checkpoints not found at {project_root}. Set ACE_STEP_PROJECT_ROOT "
            "or ACE_STEP_MODEL_ID so the weights can be downloaded at runtime."
        )
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        fail("huggingface_hub is required to download ACE-Step weights (pip install huggingface-hub)")
    print(f"[ace_step_generate] downloading {model_id} into {project_root} (cached afterwards)")
    project_root.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=model_id, local_dir=str(project_root))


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
            "https://github.com/ACE-Music/ACE-Step-1.5 (see README) or set ACE_STEP_COMMAND "
            "to your own generation command. Use MOCK_MODE=true to test without a GPU."
        )

    models_dir = Path(os.environ.get("MODELS_DIR", "data/models"))
    project_root = Path(os.environ.get("ACE_STEP_PROJECT_ROOT", models_dir / "ace-step"))
    checkpoint_dir = Path(os.environ.get("ACE_STEP_CHECKPOINT_DIR", project_root / "checkpoints"))
    ensure_model_dir(project_root, args.model_id)

    device = os.environ.get("ACE_STEP_DEVICE", "cuda")
    config_path = os.environ.get("ACE_STEP_CONFIG", "acestep-v15-turbo")
    lm_model = os.environ.get("ACE_STEP_LM_MODEL", "acestep-5Hz-lm-0.6B")
    backend = os.environ.get("ACE_STEP_BACKEND", "vllm")
    offload = os.environ.get("ACE_STEP_OFFLOAD_TO_CPU", "").lower() in ("1", "true", "yes")
    quantization = os.environ.get("ACE_STEP_QUANTIZATION", "")

    print(f"[ace_step_generate] loading ACE-Step (device={device}, config={config_path})")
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

    lyrics = Path(args.lyrics_file).read_text(encoding="utf-8").strip()
    params = GenerationParams(
        task_type="text2music",
        caption=args.prompt,
        lyrics=lyrics or "[Instrumental]",
        instrumental=not lyrics,
        vocal_language=args.language or "unknown",
        duration=float(args.duration),
        seed=args.seed if args.seed is not None else -1,
        thinking=True,
    )
    config = GenerationConfig(batch_size=1, audio_format="wav")
    save_dir = Path(args.output).parent
    save_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ace_step_generate] generating {args.duration:.0f}s of music")
    result = generate_music(dit_handler, llm_handler, params, config, save_dir=str(save_dir))
    if not result.success or not result.audios:
        fail(f"ACE-Step generation failed: {result.error or result.status_message}")

    audio_path = Path(result.audios[0]["path"])
    if not audio_path.is_file():
        fail(f"ACE-Step reported success but the audio file is missing: {audio_path}")
    convert_if_needed(audio_path, Path(args.output))
    print(f"[ace_step_generate] wrote {args.output}")


if __name__ == "__main__":
    main()
