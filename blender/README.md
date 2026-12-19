# Blender scene scripts

These scripts run inside **headless Blender 5.3** (Eevee by default) and are
invoked by the worker (`app/pipeline/blender_runner.py`):

```bash
# 1. build a reusable scene from the worker's scene manifest
blender -b --factory-startup --python blender/build_scene.py -- \
    --manifest /data/work/jobs/<job_id>/scene/scene.json \
    --output   /data/work/jobs/<job_id>/scene/scene.blend

# 2. render one shot at a time (checkpointed per shot by the worker)
blender -b /data/work/jobs/<job_id>/scene/scene.blend \
    --python blender/render_shots.py -- \
    --manifest /data/work/jobs/<job_id>/scene/scene.json \
    --shot 0 --output /data/work/jobs/<job_id>/shots/shot_0000.mp4
```

## What `build_scene.py` does

- Applies resolution (1080p / 4K), FPS, Eevee samples and colour management.
- Creates a ground, coloured key/fill/rim lights and a title text object.
- Imports reusable environments (`.blend`, FBX or glTF) referenced by the job.
- Imports a character FBX, normalises its scale and retargets a Mixamo FBX
  animation onto its armature as a looping NLA strip.
- Animates the camera per shot (orbit, dolly-in, crane-up, low angle,
  top-down, side-track) aimed at a tracked target.

## What `render_shots.py` does

- Restricts the timeline to the requested shot's frame range.
- Renders H.264 MP4 through Blender's FFmpeg writer.

The engine is always resolved from the identifiers the running Blender build
actually exposes, so the scripts keep working if Eevee's enum name changes
between releases (`BLENDER_EEVEE_NEXT` -> `BLENDER_EEVEE` -> ...).
