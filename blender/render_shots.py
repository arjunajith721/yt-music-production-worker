"""Render one shot of a prepared scene to an MP4.

Usage:
    blender -b scene.blend --python blender/render_shots.py -- \
        --manifest scene.json --shot 0 --output shots/shot_0000.mp4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import bpy


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Render one shot")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--shot", type=int, required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def pick_engine(preferred: str) -> str:
    engines = [item.identifier for item in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items]
    if not engines:
        return preferred
    if preferred in engines:
        return preferred
    for candidate in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "BLENDER_WORKBENCH"):
        if candidate in engines:
            return candidate
    return engines[0]


def configure_output(scene: bpy.types.Scene, output: Path) -> None:
    scene.render.image_settings.file_format = "FFMPEG"
    ffmpeg = scene.render.ffmpeg
    ffmpeg.format = "MPEG4"
    ffmpeg.codec = "H264"
    try:
        ffmpeg.constant_rate_factor = "HIGH"
    except TypeError:
        pass
    try:
        ffmpeg.ffmpeg_preset = "GOOD"
    except TypeError:
        pass
    ffmpeg.audio_codec = "NONE"
    scene.render.filepath = str(output.with_suffix(""))
    scene.render.use_file_extension = True


def main() -> None:
    args = parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    shot = next((entry for entry in manifest.get("shots", []) if int(entry["index"]) == args.shot), None)
    if shot is None:
        raise SystemExit(f"shot {args.shot} not found in manifest")

    scene = bpy.context.scene
    fps = int(manifest.get("fps", 30))
    scene.render.fps = fps
    scene.render.resolution_x = int(manifest.get("width", 1920))
    scene.render.resolution_y = int(manifest.get("height", 1080))
    scene.render.resolution_percentage = 100

    engine = pick_engine(manifest.get("render_engine") or "BLENDER_EEVEE_NEXT")
    try:
        scene.render.engine = engine
    except TypeError:
        pass
    eevee = getattr(scene, "eevee", None)
    if eevee is not None and hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = int(manifest.get("samples", 32))

    scene.frame_start = round(float(shot["start"]) * fps) + 1
    scene.frame_end = max(scene.frame_start + 1, round(float(shot["end"]) * fps))
    scene.frame_step = 1

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    configure_output(scene, output)

    print(f"[render_shots] shot {args.shot}: frames {scene.frame_start}-{scene.frame_end} -> {output}")
    bpy.ops.render.render(animation=True)

    if not output.is_file():
        # Blender may have written the file without/with a different extension.
        candidates = list(output.parent.glob(output.stem + ".*"))
        if candidates:
            candidates[0].replace(output)
    if not output.is_file():
        raise SystemExit(f"[render_shots] render produced no file at {output}")


if __name__ == "__main__":
    main()
