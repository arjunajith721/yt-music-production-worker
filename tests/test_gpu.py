import asyncio

import pytest

from app.gpu import GPUError, GPUModelManager

from .conftest import make_settings


def test_mock_gpu_snapshot(tmp_path):
    settings = make_settings(tmp_path)
    gpu = GPUModelManager(settings, mock=True)
    snapshot = gpu.snapshot()
    assert snapshot.available is True
    assert snapshot.mock is True
    assert snapshot.devices[0]["name"].startswith("Mock GPU")
    assert snapshot.model_slots == 1


def test_gpu_disabled(tmp_path):
    settings = make_settings(tmp_path, gpu_enabled=False)
    gpu = GPUModelManager(settings, mock=True)
    assert gpu.snapshot().available is False


async def test_model_slots_are_exclusive(tmp_path):
    settings = make_settings(tmp_path, gpu_model_slots=1, release_models_after_stage=False)
    gpu = GPUModelManager(settings, mock=True)

    async def acquire_second():
        async with gpu.model_slot("second"):
            return True

    async with gpu.model_slot("first"):
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(acquire_second(), timeout=0.1)
    # after the first slot is released the second acquisition succeeds
    assert await asyncio.wait_for(acquire_second(), timeout=1)


async def test_unload_called_after_stage(tmp_path):
    settings = make_settings(tmp_path, release_models_after_stage=True)
    gpu = GPUModelManager(settings, mock=True)
    unloaded: list[str] = []
    async with gpu.model_slot("music", unload=lambda: unloaded.append("music")):
        assert gpu.snapshot().loaded_models == ["music"]
    assert unloaded == ["music"]
    assert gpu.snapshot().loaded_models == []


async def test_memory_limit_rejected(tmp_path):
    settings = make_settings(tmp_path, gpu_memory_limit_mb=100)
    gpu = GPUModelManager(settings, mock=True)
    with pytest.raises(GPUError, match="GPU_MEMORY_LIMIT_MB"):
        async with gpu.model_slot("big", estimated_vram_mb=500):
            pass
