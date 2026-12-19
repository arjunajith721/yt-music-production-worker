"""Pipeline stages: download -> music -> scene -> (AI video) -> render -> assemble."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import mimetypes
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..logging_setup import get_logger
from ..schemas import Artifact, JobState
from .assets import download_job_assets
from .base import Stage, StageContext, StageError
from .blender_runner import BlenderError, BlenderRunner
from .lyrics import build_srt, resolve_lyrics
from .media import CommandError, FFmpeg, sha256_file
from .mock_media import write_png
from .music import MusicGenerationError, MusicRequest, create_music_generator
from .video import VideoGenerationError, VideoRequest, create_video_generator

logger = get_logger(__name__)

RESOLUTIONS = {"1080p": (1920, 1080), "4k": (3840, 2160)}
PALETTES = [
    ("#1b3a5c", "#f2a65a"),
    ("#2d1b4e", "#e94560"),
    ("#0b3d2e", "#f9c74f"),
    ("#3d0b1f", "#ff8fa3"),
    ("#1c2541", "#5bc0be"),
    ("#4a2c0f", "#ffd166"),
]
CAMERA_PRESETS = ["orbit", "dolly_in", "crane_up", "low_angle", "top_down", "side_track"]
LANGUAGE_NAMES = {"ml": "Malayalam", "hi": "Hindi", "en": "English", "ta": "Tamil", "te": "Telugu", "kn": "Kannada"}


def resolution_size(resolution: str) -> tuple[int, int]:
    return RESOLUTIONS.get(resolution, RESOLUTIONS["1080p"])


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    value = value.lstrip("#")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def _ffmpeg_color(rgb: tuple[int, int, int]) -> str:
    return "0x{:02x}{:02x}{:02x}".format(*rgb)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def build_music_prompt(request) -> str:
    language = LANGUAGE_NAMES.get(request.language.split("-")[0], request.language)
    parts = [
        f"{request.genre} song",
        f"for a YouTube music video titled '{request.title}'",
        f"vocals in {language}" if (request.lyrics or request.generate_lyrics) else "instrumental",
        "cinematic arrangement, warm mix, radio ready master",
    ]
    if request.prompt:
        parts.append(request.prompt)
    return ", ".join(parts)


class DownloadStage(Stage):
    name = "download"
    status = JobState.DOWNLOADING

    async def run(self, ctx: StageContext) -> None:
        await ctx.check_cancelled()
        assets_dir = ctx.path("assets")
        assets_dir.mkdir(parents=True, exist_ok=True)
        downloaded = await download_job_assets(
            ctx.request.assets, ctx.settings, assets_dir
        )
        # Persist the input assets too, so a resumed job can restore them from
        # object storage instead of silently rendering without a character.
        for asset in downloaded:
            await ctx.persist(f"assets/{asset.path.name}", asset.path)
        manifest = [
            {
                "kind": asset.kind,
                "url": asset.url,
                "path": str(asset.path.relative_to(ctx.workdir)).replace("\\", "/"),
                "size_bytes": asset.size_bytes,
            }
            for asset in downloaded
        ]
        manifest_path = _write_json(ctx.path("assets", "assets.json"), {"assets": manifest})
        await ctx.persist("assets.json", manifest_path)
        await ctx.progress(8, f"{len(manifest)} input asset(s) ready")


class MusicStage(Stage):
    name = "music"
    status = JobState.GENERATING_MUSIC

    async def run(self, ctx: StageContext) -> None:
        await ctx.check_cancelled()
        request = ctx.request
        lyrics = resolve_lyrics(request.lyrics, request.generate_lyrics, request.language, request.title, request.genre)
        lyrics_path = ctx.path("lyrics.txt")
        lyrics_path.parent.mkdir(parents=True, exist_ok=True)
        lyrics_path.write_text(lyrics.text, encoding="utf-8")
        _write_json(
            ctx.path("lyrics_meta.json"),
            {"language": lyrics.language, "source": lyrics.source, "instrumental": lyrics.instrumental},
        )
        await ctx.persist("lyrics.txt", lyrics_path)
        await ctx.persist("lyrics_meta.json", ctx.path("lyrics_meta.json"))

        music_path = ctx.path("music", "music.wav")
        generator = create_music_generator(ctx.settings, ctx.mock)
        estimated = 0 if ctx.mock else ctx.settings.ace_step_vram_mb
        try:
            async with ctx.gpu.model_slot("ace-step-1.5", unload=generator.unload, estimated_vram_mb=estimated):
                await ctx.check_cancelled()
                result = await generator.generate(
                    MusicRequest(
                        prompt=build_music_prompt(request),
                        lyrics=lyrics.text,
                        language=request.language,
                        genre=request.genre,
                        duration=float(request.duration_seconds),
                        seed=request.seed,
                        output=music_path,
                        lyrics_file=lyrics_path,
                        title=request.title,
                    )
                )
        except (MusicGenerationError, CommandError) as exc:
            raise StageError(str(exc), retryable=True) from exc
        finally:
            generator.unload()

        if not result.path.is_file() or result.path.stat().st_size < 1024:
            raise StageError("music generation produced no usable audio", retryable=False)
        if result.path.read_bytes()[:4] != b"RIFF":
            raise StageError("music generation did not produce a WAV file", retryable=False)

        duration = float(request.duration_seconds)
        ffmpeg = FFmpeg(ctx.settings.ffmpeg_bin, ctx.settings.ffprobe_bin)
        if not ctx.mock and ffmpeg.available:
            probed = await ffmpeg.probe_duration(result.path)
            if probed and probed > 1:
                duration = probed
                if probed < float(request.duration_seconds) - 2.0:
                    raise StageError(
                        f"ACE-Step produced {probed:.1f}s of audio but {request.duration_seconds}s was "
                        "requested; refusing to silently shorten the track",
                        retryable=True,
                    )

        # Compressed preview for quick listening / YouTube upload metadata.
        mp3_path = ctx.path("music", "music.mp3")
        mp3_created = False
        if ffmpeg.available:
            try:
                await ffmpeg.transcode_mp3(
                    result.path, mp3_path, log_path=ctx.path("logs", "ffmpeg_mp3.log")
                )
            except CommandError as exc:
                raise StageError(f"MP3 preview generation failed: {exc}", retryable=True) from exc
            if not mp3_path.is_file() or mp3_path.stat().st_size == 0:
                raise StageError("MP3 preview generation produced no file", retryable=True)
            mp3_created = True

        metadata = {
            **result.metadata,
            "prompt": build_music_prompt(request),
            "duration_seconds": duration,
            "language": request.language,
            "genre": request.genre,
            "lyrics_source": lyrics.source,
            "instrumental": lyrics.instrumental,
            "lyrics_sha256": hashlib.sha256(lyrics.text.encode("utf-8")).hexdigest(),
            "wav_sha256": sha256_file(result.path),
            "wav_size_bytes": result.path.stat().st_size,
            "mp3_preview": mp3_created,
            "mp3_sha256": sha256_file(mp3_path) if mp3_created else None,
        }
        meta_path = _write_json(ctx.path("music_meta.json"), metadata)
        await ctx.persist("music.wav", result.path)
        if mp3_created:
            await ctx.persist("music.mp3", mp3_path)
        await ctx.persist("music_meta.json", meta_path)
        await ctx.progress(42, f"Music ready ({duration:.1f}s, {result.backend})")


class ScenePrepStage(Stage):
    name = "scene"
    status = JobState.PREPARING_SCENE

    async def run(self, ctx: StageContext) -> None:
        await ctx.check_cancelled()
        request = ctx.request
        music_meta_path = await ctx.ensure_local("music_meta.json", ctx.path("music_meta.json"))
        music_meta = _load_json(music_meta_path) if music_meta_path else {}
        duration = float(music_meta.get("duration_seconds") or request.duration_seconds)
        lyrics_path = await ctx.ensure_local("lyrics.txt", ctx.path("lyrics.txt"))
        lyric_lines = []
        if lyrics_path and lyrics_path.is_file():
            lyric_lines = [
                line.strip()
                for line in lyrics_path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.strip().startswith("[")
            ]

        assets_manifest_path = await ctx.ensure_local("assets.json", ctx.path("assets", "assets.json"))
        assets: dict[str, str] = {}
        if assets_manifest_path and assets_manifest_path.is_file():
            for entry in _load_json(assets_manifest_path).get("assets", []):
                relative = entry["path"]
                local = ctx.path(*relative.split("/"))
                restored = await ctx.ensure_local(f"assets/{Path(relative).name}", local)
                if restored is None:
                    logger.warning("input asset missing and not checkpointed", extra={"asset": relative})
                    continue
                assets.setdefault(entry["kind"], relative)

        width, height = resolution_size(request.resolution)
        seed = request.seed if request.seed is not None else random.SystemRandom().randrange(0, 2**32)
        rng = random.Random(seed)
        intro_seconds = min(5.0, max(2.0, duration * 0.1)) if request.use_wan else 0.0
        shot_total = max(2.0, duration - intro_seconds)
        requested_shots = request.shots or max(4, math.ceil(duration / 8))
        shot_count = max(1, min(requested_shots, ctx.settings.max_shots, len(PALETTES) * 10))
        shot_length = shot_total / shot_count

        shots = []
        for index in range(shot_count):
            start = index * shot_length
            end = shot_total if index == shot_count - 1 else (index + 1) * shot_length
            palette = PALETTES[index % len(PALETTES)]
            preset = CAMERA_PRESETS[index % len(CAMERA_PRESETS)]
            lyric = lyric_lines[index % len(lyric_lines)] if lyric_lines else ""
            shots.append(
                {
                    "index": index,
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "duration": round(end - start, 3),
                    "camera": {
                        "preset": preset,
                        "azimuth": round(rng.uniform(0, 360), 2),
                        "radius": round(rng.uniform(6.0, 12.0), 2),
                        "height": round(rng.uniform(0.8, 4.0), 2),
                        "fov": round(rng.uniform(35, 60), 2),
                    },
                    "palette": list(palette),
                    "color": list(_hex_to_rgb(palette[0])),
                    "accent": list(_hex_to_rgb(palette[1])),
                    "lyric": lyric,
                }
            )

        manifest = {
            "job_id": ctx.job_id,
            "title": request.title,
            "fps": request.fps,
            "width": width,
            "height": height,
            "resolution": request.resolution,
            "duration": duration,
            "music_duration": duration,
            "intro_seconds": intro_seconds,
            "seed": seed,
            "language": request.language,
            "genre": request.genre,
            "render_engine": ctx.settings.blender_render_engine,
            "samples": ctx.settings.render_samples,
            "assets": assets,
            "shots": shots,
            "mock": ctx.mock,
        }
        scene_path = _write_json(ctx.path("scene", "scene.json"), manifest)
        await ctx.persist("scene.json", scene_path)

        if not ctx.mock:
            blender = BlenderRunner(ctx.settings)
            try:
                blend = await blender.build_scene(
                    scene_path,
                    ctx.path("scene", "scene.blend"),
                    ctx.path("logs", "blender_build.log"),
                    timeout=min(ctx.settings.job_timeout_seconds, 1800),
                )
            except BlenderError as exc:
                raise StageError(str(exc), retryable=True) from exc
            await ctx.persist("scene.blend", blend)

        await ctx.progress(48, f"Scene prepared: {shot_count} shots, {width}x{height}")


class WanStage(Stage):
    name = "ai_video"
    status = JobState.RENDERING

    def enabled(self, ctx: StageContext) -> bool:
        return ctx.request.use_wan

    async def run(self, ctx: StageContext) -> None:
        if not ctx.settings.allow_wan:
            raise StageError("Wan video generation requested but ALLOW_WAN=false", retryable=False)
        await ctx.check_cancelled()
        scene_path = await ctx.ensure_local("scene.json", ctx.path("scene", "scene.json"))
        if scene_path is None:
            raise StageError("scene manifest missing before AI video generation")
        scene = _load_json(scene_path)
        intro_seconds = float(scene.get("intro_seconds") or 0.0)
        if intro_seconds <= 0:
            return
        output = ctx.path("wan", "intro.mp4")
        generator = create_video_generator(ctx.settings, ctx.mock)
        estimated = 0 if ctx.mock else ctx.settings.wan_vram_mb
        try:
            async with ctx.gpu.model_slot("wan-2.2", unload=generator.unload, estimated_vram_mb=estimated):
                await ctx.check_cancelled()
                result = await generator.generate(
                    VideoRequest(
                        prompt=(
                            f"cinematic music video intro, {ctx.request.genre}, {ctx.request.title}, "
                            f"{'Malayalam' if ctx.request.language.startswith('ml') else ctx.request.language} mood"
                        ),
                        duration=intro_seconds,
                        output=output,
                        width=int(scene["width"]),
                        height=int(scene["height"]),
                        fps=int(scene["fps"]),
                        seed=ctx.request.seed,
                    )
                )
        except VideoGenerationError as exc:
            raise StageError(str(exc), retryable=True) from exc
        finally:
            generator.unload()

        intro_name = f"wan_intro{result.path.suffix or '.mp4'}"
        await ctx.persist(intro_name, result.path)
        await ctx.progress(52, f"AI intro clip ready ({result.backend})")


class RenderStage(Stage):
    name = "render"
    status = JobState.RENDERING

    async def run(self, ctx: StageContext) -> None:
        scene_path = await ctx.ensure_local("scene.json", ctx.path("scene", "scene.json"))
        if scene_path is None:
            raise StageError("scene manifest missing")
        scene = _load_json(scene_path)
        shots = scene["shots"]
        ffmpeg = FFmpeg(ctx.settings.ffmpeg_bin, ctx.settings.ffprobe_bin)
        blender = BlenderRunner(ctx.settings)
        blend_path = ctx.path("scene", "scene.blend")
        if not ctx.mock:
            blend_ok = await ctx.ensure_local("scene.blend", blend_path)
            if not blend_ok:
                raise StageError("scene.blend missing - cannot render without a built scene")

        failures: list[str] = []
        for position, shot in enumerate(shots):
            await ctx.check_cancelled()
            index = int(shot["index"])
            suffix = ".mp4" if (ctx.mock and ffmpeg.available) or not ctx.mock else ".png"
            shot_path = ctx.path("shots", f"shot_{index:04d}{suffix}")
            if await ctx.ensure_shot_local(index, shot_path):
                continue
            try:
                if ctx.mock:
                    if ffmpeg.available:
                        await ffmpeg.make_color_clip(
                            shot_path,
                            duration=float(shot["duration"]),
                            width=int(scene["width"]),
                            height=int(scene["height"]),
                            fps=int(scene["fps"]),
                            color=_ffmpeg_color(tuple(shot.get("color") or (30, 30, 60))),
                            log_path=ctx.path("logs", f"ffmpeg_shot_{index:04d}.log"),
                        )
                    else:
                        write_png(
                            shot_path,
                            640,
                            360,
                            tuple(shot.get("color") or (30, 30, 60)),
                            tuple(shot.get("accent") or (200, 120, 60)),
                        )
                else:
                    await blender.render_shot(
                        blend_path,
                        scene_path,
                        index,
                        shot_path,
                        ctx.path("logs", f"blender_shot_{index:04d}.log"),
                        timeout=min(ctx.settings.job_timeout_seconds, 1800),
                    )
                await ctx.persist_shot(index, shot_path)
            except Exception as exc:
                logger.exception("shot failed", extra={"job_id": ctx.job_id, "shot": index})
                failures.append(f"shot {index}: {exc}")
                continue
            done = position + 1
            await ctx.progress(50 + 38 * done / len(shots), f"Rendered shot {done}/{len(shots)}")

        if failures:
            raise StageError(
                f"{len(failures)} shot(s) failed; successful shots are checkpointed and a retry resumes them. "
                + "; ".join(failures[:3]),
                retryable=True,
            )
        await ctx.progress(88, "All shots rendered")


class AssembleStage(Stage):
    name = "assemble"
    status = JobState.ASSEMBLING

    async def run(self, ctx: StageContext) -> None:
        await ctx.check_cancelled()
        scene_path = await ctx.ensure_local("scene.json", ctx.path("scene", "scene.json"))
        if scene_path is None:
            raise StageError("scene manifest missing")
        scene = _load_json(scene_path)
        music_path = await ctx.ensure_local("music.wav", ctx.path("music", "music.wav"))
        if music_path is None:
            raise StageError("music.wav missing")
        lyrics_path = await ctx.ensure_local("lyrics.txt", ctx.path("lyrics.txt"))
        lyrics_text = lyrics_path.read_text(encoding="utf-8") if lyrics_path and lyrics_path.is_file() else ""

        output_dir = ctx.path("output")
        output_dir.mkdir(parents=True, exist_ok=True)

        shot_paths: list[Path] = []
        for shot in scene["shots"]:
            index = int(shot["index"])
            candidates = [ctx.path("shots", f"shot_{index:04d}.mp4"), ctx.path("shots", f"shot_{index:04d}.png")]
            restored = False
            for candidate in candidates:
                if await ctx.ensure_shot_local(index, candidate):
                    shot_paths.append(candidate)
                    restored = True
                    break
            if not restored:
                raise StageError(f"rendered shot {index} is missing (checkpoint incomplete)")

        intro_path: Path | None = None
        for name in ctx.checkpoint.data:
            if name.startswith("wan_intro"):
                intro_path = ctx.path("wan", name)
                await ctx.ensure_local(name, intro_path)
                break
        if intro_path is not None and intro_path.suffix == ".mp4":
            shot_paths.insert(0, intro_path)
        elif intro_path is not None:
            logger.warning("AI intro is not a video file, ignoring in assembly", extra={"path": intro_path.name})
            intro_path = None

        duration = float(scene.get("music_duration") or scene.get("duration") or ctx.request.duration_seconds)
        srt_path = output_dir / "lyrics.srt"
        if lyrics_text.strip():
            srt_path.write_text(build_srt(lyrics_text, duration), encoding="utf-8")

        ffmpeg = FFmpeg(ctx.settings.ffmpeg_bin, ctx.settings.ffprobe_bin)
        final_path = output_dir / "final.mp4"
        thumbnail_path = output_dir / "thumbnail.jpg"
        artifacts_paths: list[Path] = []
        assembled = False
        metadata_upscaled = False

        if ffmpeg.available:
            if any(path.suffix.lower() != ".mp4" for path in shot_paths):
                if not ctx.mock:
                    raise StageError("cannot assemble: non-video shot outputs present")
                logger.warning("non-video shots present, skipping ffmpeg assembly in mock mode")
            else:
                try:
                    await ffmpeg.assemble(
                        shot_paths,
                        music_path,
                        final_path,
                        subtitles=(
                            srt_path
                            if (ctx.request.subtitles and srt_path.is_file() and srt_path.stat().st_size)
                            else None
                        ),
                        workdir=output_dir,
                        log_path=ctx.path("logs", "ffmpeg_assemble.log"),
                    )
                except CommandError as exc:
                    raise StageError(f"FFmpeg assembly failed: {exc}\n{exc.log_tail}", retryable=True) from exc
                await ffmpeg.extract_thumbnail(final_path, thumbnail_path)
                artifacts_paths.extend([final_path, thumbnail_path])
                native_size = (int(scene.get("width", 0)), int(scene.get("height", 0)))
                if ctx.settings.upscale_final_to_4k and native_size != (3840, 2160):
                    upscaled_path = output_dir / "final_4k.mp4"
                    try:
                        await ffmpeg.upscale_to_4k(
                            final_path, upscaled_path, log_path=ctx.path("logs", "ffmpeg_upscale.log")
                        )
                    except CommandError as exc:
                        raise StageError(f"4K upscale failed: {exc}\n{exc.log_tail}", retryable=True) from exc
                    artifacts_paths.append(upscaled_path)
                    metadata_upscaled = True
                assembled = True

        if not assembled:
            if not ctx.mock:
                raise StageError("ffmpeg is required to assemble the final video")
            manifest_path = _write_json(
                output_dir / "final.manifest.json",
                {
                    "mock": True,
                    "note": "MOCK assembly: ffmpeg unavailable, no final video was produced",
                    "shots": [str(p) for p in shot_paths],
                    "music": str(music_path),
                    "duration_seconds": duration,
                },
            )
            artifacts_paths.append(manifest_path)

        if srt_path.is_file() and srt_path.stat().st_size:
            artifacts_paths.append(srt_path)

        metadata = {
            "job_id": ctx.job_id,
            "title": ctx.request.title,
            "mock": ctx.mock,
            "note": "MOCK outputs are placeholders, not AI generated media" if ctx.mock else None,
            "language": ctx.request.language,
            "genre": ctx.request.genre,
            "duration_seconds": duration,
            "resolution": scene.get("resolution"),
            "width": scene.get("width"),
            "height": scene.get("height"),
            "fps": scene.get("fps"),
            "shots": len(scene.get("shots", [])),
            "wan_intro": intro_path is not None,
            "assembled_with_ffmpeg": assembled,
            "upscaled_4k": metadata_upscaled,
            "generated_at": datetime.now(UTC).isoformat(),
        }
        music_meta_path = await ctx.ensure_local("music_meta.json", ctx.path("music_meta.json"))
        if music_meta_path and music_meta_path.is_file():
            metadata["music"] = _load_json(music_meta_path)
            artifacts_paths.append(music_meta_path)
        music_mp3_path = await ctx.ensure_local("music.mp3", ctx.path("music", "music.mp3"))
        if music_mp3_path is not None:
            artifacts_paths.append(music_mp3_path)
        metadata_path = _write_json(output_dir / "metadata.json", metadata)
        artifacts_paths.append(metadata_path)

        artifacts = await self._publish(ctx, artifacts_paths, music_path)
        await ctx.jobs.set_artifacts(ctx.job_id, artifacts)
        await ctx.progress(99, f"Assembled {len(artifacts)} artifact(s)")

    async def _publish(self, ctx: StageContext, paths: list[Path], music_path: Path) -> list[Artifact]:
        entries: list[tuple[Path, str]] = [(path, path.name) for path in paths]
        entries.append((music_path, "music.wav"))
        artifacts: list[Artifact] = []
        for path, name in entries:
            if not path.is_file():
                continue
            key = f"jobs/{ctx.job_id}/artifacts/{name}"
            await asyncio.to_thread(ctx.storage.put_file, key, path)
            content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
            artifacts.append(
                Artifact(
                    name=name,
                    key=key,
                    size_bytes=path.stat().st_size,
                    content_type=content_type,
                    sha256=sha256_file(path),
                    mock=ctx.mock,
                )
            )
        return artifacts


DEFERRED_STAGES = ["download", "music", "scene", "ai_video", "render", "assemble"]


def default_stages() -> list[Stage]:
    return [
        DownloadStage(),
        MusicStage(),
        ScenePrepStage(),
        WanStage(),
        RenderStage(),
        AssembleStage(),
    ]
