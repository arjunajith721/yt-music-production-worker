"""Build a reusable music-video scene from a JSON manifest.

Usage (headless):
    blender -b --factory-startup --python blender/build_scene.py -- \
        --manifest /data/work/jobs/<id>/scene/scene.json \
        --output   /data/work/jobs/<id>/scene/scene.blend

The manifest is produced by the worker (see app/pipeline/stages.py).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="Build a music video scene")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def load_manifest(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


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


def setup_render(scene: bpy.types.Scene, manifest: dict) -> None:
    engine = pick_engine(manifest.get("render_engine") or "BLENDER_EEVEE_NEXT")
    try:
        scene.render.engine = engine
    except TypeError:
        pass
    scene.render.resolution_x = int(manifest.get("width", 1920))
    scene.render.resolution_y = int(manifest.get("height", 1080))
    scene.render.resolution_percentage = 100
    scene.render.fps = int(manifest.get("fps", 30))
    scene.render.film_transparent = False
    eevee = getattr(scene, "eevee", None)
    if eevee is not None and hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = int(manifest.get("samples", 32))
    try:
        scene.view_settings.view_transform = "AgX"
    except TypeError:
        try:
            scene.view_settings.view_transform = "Filmic"
        except TypeError:
            pass
    scene.view_settings.look = "None"


def setup_world(scene: bpy.types.Scene, color: tuple[float, float, float] = (0.012, 0.016, 0.04)) -> None:
    world = scene.world or bpy.data.worlds.new("World")
    scene.world = world
    world.use_nodes = True
    background = next((node for node in world.node_tree.nodes if node.type == "BACKGROUND"), None)
    if background is not None:
        background.inputs[0].default_value = (*color, 1.0)
        background.inputs[1].default_value = 1.0


def make_material(
    name: str,
    base_color: tuple[float, float, float],
    *,
    metallic: float = 0.0,
    roughness: float = 0.5,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    bsdf = next(node for node in material.node_tree.nodes if node.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission_strength:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*base_color, 1.0)
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = (*base_color, 1.0)
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return material


def hex_to_rgb(value: str) -> tuple[float, float, float]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def create_ground(palette: list[str]) -> None:
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, 0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    material = make_material("GroundMaterial", hex_to_rgb(palette[0]), roughness=0.25, metallic=0.1)
    ground.data.materials.append(material)


def add_environment(env_path: Path, palette: list[str]) -> None:
    suffix = env_path.suffix.lower()
    if suffix == ".blend":
        with bpy.data.libraries.load(str(env_path), link=False) as (data_from, data_to):
            data_to.objects = list(data_from.objects)
        for obj in data_to.objects:
            if obj is not None:
                bpy.context.scene.collection.objects.link(obj)
    elif suffix == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(env_path))
    elif suffix in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(env_path))
    else:
        print(f"[build_scene] unsupported environment format: {env_path.name}")
        return
    for obj in bpy.context.selected_objects:
        if obj.type == "MESH":
            material = make_material(f"Env_{obj.name}", hex_to_rgb(palette[1]), metallic=0.2, roughness=0.4)
            obj.data.materials.append(material)


def normalize_object_size(obj: bpy.types.Object, target_height: float = 1.8) -> None:
    """Imported FBX models arrive at arbitrary scales - bring them to human size."""
    meshes = [child for child in obj.children_recursive if child.type == "MESH"]
    if not meshes:
        return
    bpy.context.view_layer.update()
    corners = []
    for mesh in meshes:
        corners.extend(mesh.matrix_world @ Vector(corner) for corner in mesh.bound_box)
    height = max(c.z for c in corners) - min(c.z for c in corners)
    if height <= 0:
        return
    scale = target_height / height
    obj.scale = (obj.scale.x * scale, obj.scale.y * scale, obj.scale.z * scale)
    bpy.context.view_layer.update()


def add_character(fbx_path: Path, animation_path: Path | None, fps: int, total_frames: int) -> bpy.types.Object | None:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    imported = [obj for obj in bpy.data.objects if obj not in before]
    armatures = [obj for obj in imported if obj.type == "ARMATURE"]
    roots = [obj for obj in imported if obj.parent is None]
    character = armatures[0] if armatures else (roots[0] if roots else None)
    if character is None:
        return None
    normalize_object_size(character)
    character.location = (0, 0, 0)
    character.rotation_euler = (0, 0, 0)

    if animation_path and armatures:
        attach_mixamo_animation(armatures[0], animation_path, total_frames)
    return character


def attach_mixamo_animation(armature: bpy.types.Object, fbx_path: Path, total_frames: int) -> None:
    """Import a Mixamo FBX and retarget its action onto the character armature."""
    objects_before = set(bpy.data.objects)
    actions_before = set(bpy.data.actions)
    try:
        bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    except RuntimeError as exc:
        print(f"[build_scene] could not import animation: {exc}")
        return
    new_actions = [action for action in bpy.data.actions if action not in actions_before]
    for obj in [obj for obj in bpy.data.objects if obj not in objects_before]:
        bpy.data.objects.remove(obj, do_unlink=True)
    if not new_actions:
        print("[build_scene] no action found in animation FBX")
        return
    action = new_actions[0]
    action.use_fake_user = True
    armature.animation_data_create()
    armature.animation_data.action = action
    start, end = action.frame_range
    length = max(1.0, end - start)
    track = armature.animation_data.nla_tracks.new()
    track.name = "Mixamo"
    strip = track.strips.new(action.name, int(start), action)
    strip.repeat = max(1.0, math.ceil(total_frames / length))
    armature.animation_data.action = None


def add_lights(palette: list[str]) -> None:
    key_color = hex_to_rgb(palette[1])
    specs = [
        ("Key", key_color, 1400.0, (4.0, -5.0, 6.0), 5.0),
        ("Fill", (0.25, 0.45, 0.9), 500.0, (-5.0, -2.0, 3.5), 6.0),
        ("Rim", (0.9, 0.3, 0.55), 900.0, (0.0, 6.0, 4.0), 4.0),
    ]
    for name, color, energy, location, size in specs:
        light_data = bpy.data.lights.new(name=f"{name}Light", type="AREA")
        light_data.energy = energy
        light_data.color = color
        light_data.size = size
        light = bpy.data.objects.new(f"{name}Light", light_data)
        bpy.context.scene.collection.objects.link(light)
        light.location = location
        direction = Vector((0, 0, 1.0)) - light.location
        light.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def add_title(text: str, palette: list[str]) -> None:
    if not text:
        return
    curve = bpy.data.curves.new(type="FONT", name="TitleCurve")
    curve.body = text[:60]
    curve.align_x = "CENTER"
    curve.size = 0.6
    title = bpy.data.objects.new("Title", curve)
    bpy.context.scene.collection.objects.link(title)
    title.location = (0, 0, 4.2)
    title.rotation_euler = (math.radians(90), 0, 0)
    material = make_material("TitleMaterial", hex_to_rgb(palette[1]), emission_strength=6.0)
    title.data.materials.append(material)


def create_camera(manifest: dict) -> bpy.types.Object:
    scene = bpy.context.scene
    camera_data = bpy.data.cameras.new("Camera")
    camera = bpy.data.objects.new("Camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera
    camera_data.lens = 35.0

    target = bpy.data.objects.new("CameraTarget", None)
    scene.collection.objects.link(target)
    target.location = (0, 0, 1.3)
    constraint = camera.constraints.new(type="TRACK_TO")
    constraint.target = target
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"

    fps = int(manifest.get("fps", 30))
    for shot in manifest.get("shots", []):
        camera_data.lens = float(shot["camera"].get("fov", 50))
        start_frame = round(shot["start"] * fps) + 1
        end_frame = max(start_frame + 1, round(shot["end"] * fps))
        start_pos, end_pos = camera_positions(shot["camera"])
        camera.location = start_pos
        camera.keyframe_insert("location", frame=start_frame)
        camera.location = end_pos
        camera.keyframe_insert("location", frame=end_frame)
    if camera.animation_data and camera.animation_data.action:
        for fcurve in camera.animation_data.action.fcurves:
            for keyframe in fcurve.keyframe_points:
                keyframe.interpolation = "BEZIER"
    return camera


def camera_positions(camera: dict) -> tuple[Vector, Vector]:
    preset = camera.get("preset", "orbit")
    azimuth = math.radians(float(camera.get("azimuth", 45)))
    radius = float(camera.get("radius", 8.0))
    height = float(camera.get("height", 2.0))
    x = radius * math.cos(azimuth)
    y = radius * math.sin(azimuth)
    if preset == "dolly_in":
        return Vector((x * 1.5, y * 1.5, height + 1.0)), Vector((x * 0.7, y * 0.7, height))
    if preset == "crane_up":
        return Vector((x, y, max(0.4, height - 1.0))), Vector((x, y, height + 3.0))
    if preset == "low_angle":
        return Vector((x, y, 0.3)), Vector((x * 0.8, y * 0.8, 1.2))
    if preset == "top_down":
        return Vector((0.5, 0.5, radius + 6.0)), Vector((0.0, 0.0, radius + 4.0))
    if preset == "side_track":
        return Vector((-radius, -2.0, height)), Vector((radius, 2.0, height * 0.8))
    return Vector((x, y, height)), Vector((x * 0.8, y * 0.8, height * 1.2))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.manifest)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    clear_scene()
    scene = bpy.context.scene
    setup_render(scene, manifest)
    setup_world(scene)

    shot_palettes = [shot.get("palette") or ["#1b3a5c", "#f2a65a"] for shot in manifest.get("shots", [])]
    palette = shot_palettes[0] if shot_palettes else ["#1b3a5c", "#f2a65a"]

    create_ground(palette)
    add_lights(palette)
    add_title(manifest.get("title", ""), palette)

    assets = manifest.get("assets") or {}
    workdir = Path(args.manifest).resolve().parent
    for key in ("environment_blend", "environment_fbx"):
        if key in assets:
            env_path = (workdir / assets[key]).resolve()
            if env_path.is_file():
                add_environment(env_path, palette)

    fps = int(manifest.get("fps", 30))
    total_frames = max(1, round(float(manifest.get("duration", 60)) * fps))
    character_path = assets.get("character_fbx")
    animation_path = assets.get("animation_fbx")
    if character_path:
        character_file = (workdir / character_path).resolve()
        if character_file.is_file():
            add_character(
                character_file,
                (workdir / animation_path).resolve() if animation_path else None,
                fps,
                total_frames,
            )

    # decorative floating rings for depth
    for index, shot_palette in enumerate(shot_palettes[:3]):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=3.0 + index, minor_radius=0.05, location=(0, 0, 2.0 + index)
        )
        ring = bpy.context.active_object
        ring.rotation_euler = (math.radians(90), 0, 0)
        ring.data.materials.append(
            make_material(f"RingMaterial{index}", hex_to_rgb(shot_palette[1]), emission_strength=2.0)
        )

    create_camera(manifest)
    scene.frame_start = 1
    scene.frame_end = total_frames

    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    print(f"[build_scene] saved {output}")


if __name__ == "__main__":
    main()
