"""Tests for the real ACE-Step adapter with mocked model/subprocess calls."""

import json
from pathlib import Path

import pytest

from app.pipeline import music as music_module
from app.pipeline.media import CommandError, CommandResult, sha256_file
from app.pipeline.mock_media import write_wav
from app.pipeline.music import (
    ACEStepMusicGenerator,
    MockMusicGenerator,
    MusicGenerationError,
    MusicRequest,
    create_music_generator,
)

from .conftest import make_settings


def _request(tmp_path: Path, **overrides) -> MusicRequest:
    lyrics_file = tmp_path / "lyrics.txt"
    lyrics_file.write_text("line one", encoding="utf-8")
    values = {
        "prompt": "cinematic pop",
        "lyrics": "line one",
        "language": "ml",
        "genre": "pop",
        "duration": 60.0,
        "seed": 7,
        "output": tmp_path / "music" / "music.wav",
        "lyrics_file": lyrics_file,
        "title": "Test",
    }
    values.update(overrides)
    return MusicRequest(**values)


def _fake_run_command(metadata: dict | None = None, fail: bool = False):
    async def fake(args, *, timeout, cwd=None, log_path=None, env=None):
        if fail:
            raise CommandError("model exploded", 1, "CUDA out of memory")
        output = Path(args[args.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_wav(output, 1.0)
        sidecar = output.with_suffix(output.suffix + ".meta.json")
        sidecar.write_text(
            json.dumps(
                metadata
                or {
                    "config_path": "acestep-v15-xl-turbo",
                    "generation_seconds": 12.5,
                    "peak_vram_reserved_mb": 21000,
                    "sample_rate": 48000,
                }
            ),
            encoding="utf-8",
        )
        return CommandResult(0, "", "")

    return fake


async def test_real_adapter_merges_sidecar_and_hash(tmp_path, monkeypatch):
    settings = make_settings(tmp_path, mock_mode=False, ace_step_model_id="ACE-Step/acestep-v15-xl-turbo")
    monkeypatch.setattr(music_module, "run_command", _fake_run_command())
    result = await ACEStepMusicGenerator(settings).generate(_request(tmp_path))

    assert result.mock is False
    assert result.backend == "ace-step"
    assert result.metadata["config_path"] == "acestep-v15-xl-turbo"
    assert result.metadata["generation_seconds"] == 12.5
    assert result.metadata["peak_vram_reserved_mb"] == 21000
    assert result.metadata["sample_rate"] == 48000
    assert result.metadata["sha256"] == sha256_file(result.path)
    assert result.metadata["mock"] is False


async def test_real_adapter_failure_does_not_fall_back_to_mock(tmp_path, monkeypatch):
    settings = make_settings(tmp_path, mock_mode=False, ace_step_model_id="some-model")
    monkeypatch.setattr(music_module, "run_command", _fake_run_command(fail=True))
    with pytest.raises(MusicGenerationError, match="ACE-Step generation failed"):
        await ACEStepMusicGenerator(settings).generate(_request(tmp_path))


async def test_real_adapter_requires_configuration(tmp_path):
    settings = make_settings(tmp_path, mock_mode=False, ace_step_model_id="", ace_step_command="")
    with pytest.raises(MusicGenerationError, match="not configured"):
        await ACEStepMusicGenerator(settings).generate(_request(tmp_path))


async def test_real_adapter_rejects_empty_output(tmp_path, monkeypatch):
    settings = make_settings(tmp_path, mock_mode=False, ace_step_model_id="some-model")

    async def empty(args, **kwargs):
        output = Path(args[args.index("--output") + 1])
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"")
        return CommandResult(0, "", "")

    monkeypatch.setattr(music_module, "run_command", empty)
    with pytest.raises(MusicGenerationError, match="no usable audio"):
        await ACEStepMusicGenerator(settings).generate(_request(tmp_path))


async def test_mock_generator_is_labelled(tmp_path):
    generator = create_music_generator(make_settings(tmp_path), mock=True)
    assert isinstance(generator, MockMusicGenerator)
    result = await generator.generate(_request(tmp_path))
    assert result.mock is True
    assert result.metadata["mock"] is True
    assert result.path.read_bytes()[:4] == b"RIFF"
