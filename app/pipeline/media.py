"""Subprocess and FFmpeg helpers."""

from __future__ import annotations

import asyncio
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from ..logging_setup import get_logger

logger = get_logger(__name__)


class CommandError(RuntimeError):
    def __init__(self, message: str, returncode: int | None = None, log_tail: str = "") -> None:
        super().__init__(message)
        self.returncode = returncode
        self.log_tail = log_tail


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


async def run_command(
    args: list[str],
    *,
    timeout: float,
    cwd: Path | None = None,
    log_path: Path | None = None,
    env: dict[str, str] | None = None,
) -> CommandResult:
    """Run a subprocess, capture output and enforce a hard timeout.

    The full output is optionally written to ``log_path``; a short tail is
    included in the raised error so the job record stays readable.
    """
    logger.debug("running command", extra={"command": args[0], "cmd_args": args[1:6]})
    process = await asyncio.create_subprocess_exec(
        *args,
        cwd=str(cwd) if cwd else None,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(process.communicate(), timeout=timeout)
    except TimeoutError:
        process.kill()
        await process.communicate()
        raise CommandError(f"command timed out after {timeout:.0f}s: {args[0]}") from None
    stdout = stdout_b.decode("utf-8", errors="replace")
    stderr = stderr_b.decode("utf-8", errors="replace")
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            f"$ {' '.join(args)}\n\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr}\n",
            encoding="utf-8",
        )
    if process.returncode != 0:
        tail = "\n".join((stderr or stdout).strip().splitlines()[-15:])
        raise CommandError(
            f"command failed ({process.returncode}): {args[0]}", returncode=process.returncode, log_tail=tail
        )
    return CommandResult(returncode=process.returncode or 0, stdout=stdout, stderr=stderr)


def executable_exists(binary: str) -> bool:
    """True if ``binary`` is a path that exists or is on PATH."""
    if not binary:
        return False
    candidate = Path(binary)
    if candidate.is_file():
        return True
    return shutil.which(binary) is not None


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file (safe for large audio/video)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FFmpeg:
    """Thin wrapper around the ffmpeg / ffprobe binaries."""

    def __init__(self, ffmpeg_bin: str = "ffmpeg", ffprobe_bin: str = "ffprobe") -> None:
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin

    @property
    def available(self) -> bool:
        return executable_exists(self.ffmpeg_bin)

    async def make_color_clip(
        self,
        output: Path,
        *,
        duration: float,
        width: int,
        height: int,
        fps: int,
        color: str = "0x223355",
        log_path: Path | None = None,
    ) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        await run_command(
            [
                self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "lavfi", "-i", f"color=c={color}:s={width}x{height}:r={fps}:d={duration:.3f}",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
            ],
            timeout=600,
            log_path=log_path,
        )
        return output

    async def probe_duration(self, path: Path) -> float | None:
        if not executable_exists(self.ffprobe_bin):
            return None
        result = await run_command(
            [
                self.ffprobe_bin, "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            timeout=60,
        )
        try:
            return float(result.stdout.strip())
        except ValueError:
            return None

    async def assemble(
        self,
        shots: list[Path],
        audio: Path,
        output: Path,
        *,
        subtitles: Path | None = None,
        workdir: Path | None = None,
        log_path: Path | None = None,
    ) -> Path:
        """Concatenate shot clips, mux the music track and optionally burn subtitles."""
        if not shots:
            raise CommandError("no shot clips to assemble")
        output.parent.mkdir(parents=True, exist_ok=True)
        workdir = workdir or output.parent
        concat_file = workdir / "concat.txt"
        lines = []
        for shot in shots:
            escaped = shot.resolve().as_posix().replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        base_args = [
            self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(concat_file),
            "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
        ]
        if subtitles is not None:
            # Relative path + cwd keeps Windows drive letters out of the filter.
            subtitle_arg = subtitles.name
            try:
                await run_command(
                    [*base_args, "-vf", f"subtitles={subtitle_arg}", str(output)],
                    timeout=1800,
                    cwd=workdir,
                    log_path=log_path,
                )
                return output
            except CommandError:
                logger.warning("subtitle burn-in failed, encoding without subtitles", exc_info=True)
        await run_command([*base_args, str(output)], timeout=1800, cwd=workdir, log_path=log_path)
        return output

    async def extract_thumbnail(self, video: Path, output: Path, *, at_seconds: float = 1.0) -> Path:
        output.parent.mkdir(parents=True, exist_ok=True)
        await run_command(
            [
                self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-ss", f"{at_seconds:.2f}", "-i", str(video),
                "-frames:v", "1", "-q:v", "3", str(output),
            ],
            timeout=120,
        )
        return output

    async def transcode_mp3(
        self,
        source: Path,
        output: Path,
        *,
        bitrate: str = "192k",
        log_path: Path | None = None,
    ) -> Path:
        """Create a compressed MP3 preview of the generated track."""
        output.parent.mkdir(parents=True, exist_ok=True)
        await run_command(
            [
                self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
                "-i", str(source), "-vn", "-codec:a", "libmp3lame", "-b:a", bitrate,
                str(output),
            ],
            timeout=900,
            log_path=log_path,
        )
        return output

    async def upscale_to_4k(
        self,
        source: Path,
        output: Path,
        *,
        preset: str = "medium",
        threads: int | None = None,
        log_path: Path | None = None,
    ) -> Path:
        """Lanczos upscale to 3840x2160 (cheaper than native 4K rendering)."""
        output.parent.mkdir(parents=True, exist_ok=True)
        args = [
            self.ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(source),
            "-vf", "scale=3840:2160:flags=lanczos",
            "-c:v", "libx264", "-preset", preset, "-crf", "18", "-pix_fmt", "yuv420p",
        ]
        if threads:
            args += ["-threads", str(threads)]
        args += ["-c:a", "copy", "-movflags", "+faststart", str(output)]
        await run_command(args, timeout=7200, log_path=log_path)
        return output
