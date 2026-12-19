"""Tests for the FFmpeg media helpers."""

import json
import shutil

import pytest

from app.pipeline.media import FFmpeg, run_command

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg required")


async def test_upscale_to_4k(tmp_path):
    ffmpeg = FFmpeg()
    source = tmp_path / "source.mp4"
    await ffmpeg.make_color_clip(source, duration=1.0, width=320, height=180, fps=10)

    output = tmp_path / "out" / "final_4k.mp4"
    # Small preset/thread count keeps the test viable on memory-constrained CI.
    await ffmpeg.upscale_to_4k(source, output, preset="ultrafast", threads=2)
    assert output.is_file() and output.stat().st_size > 0

    probe = await run_command(
        [
            ffmpeg.ffprobe_bin, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "json", str(output),
        ],
        timeout=60,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert (stream["width"], stream["height"]) == (3840, 2160)
