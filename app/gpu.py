"""GPU detection and exclusive model-slot management.

Only one heavy model (music, video, ...) may be resident by default. Stages
acquire a slot around model use and the model is unloaded when the stage
finishes, which releases VRAM before the next stage loads something else.
"""

from __future__ import annotations

import asyncio
import contextlib
import subprocess
from collections.abc import AsyncIterator, Callable
from dataclasses import asdict, dataclass
from typing import Any

from .config import Settings
from .logging_setup import get_logger
from .schemas import GPUSnapshot

logger = get_logger(__name__)


class GPUError(RuntimeError):
    """Raised when a GPU resource cannot be acquired or a model cannot load."""


@dataclass
class GPUInfo:
    index: int
    name: str
    total_memory_mb: int
    used_memory_mb: int
    free_memory_mb: int
    utilization_percent: float | None = None
    temperature_c: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _LoadedModel:
    name: str
    unload: Callable[[], None] | None
    estimated_vram_mb: int


def _detect_with_pynvml() -> list[GPUInfo]:
    import pynvml

    pynvml.nvmlInit()
    try:
        devices: list[GPUInfo] = []
        count = pynvml.nvmlDeviceGetCount()
        for index in range(count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode()
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            utilization = None
            temperature = None
            try:
                utilization = float(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:
                pass
            try:
                temperature = float(pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU))
            except Exception:
                pass
            devices.append(
                GPUInfo(
                    index=index,
                    name=name,
                    total_memory_mb=int(memory.total // (1024 * 1024)),
                    used_memory_mb=int(memory.used // (1024 * 1024)),
                    free_memory_mb=int(memory.free // (1024 * 1024)),
                    utilization_percent=utilization,
                    temperature_c=temperature,
                )
            )
        return devices
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def _detect_with_torch() -> list[GPUInfo]:
    import torch

    if not torch.cuda.is_available():
        return []
    devices = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        free, total = torch.cuda.mem_get_info(index)
        devices.append(
            GPUInfo(
                index=index,
                name=props.name,
                total_memory_mb=int(total // (1024 * 1024)),
                used_memory_mb=int((total - free) // (1024 * 1024)),
                free_memory_mb=int(free // (1024 * 1024)),
            )
        )
    return devices


class GPUModelManager:
    def __init__(self, settings: Settings, mock: bool = False) -> None:
        self.settings = settings
        self.enabled = settings.gpu_enabled
        self.mock = mock
        self.model_slots = settings.gpu_model_slots
        self.memory_limit_mb = settings.gpu_memory_limit_mb
        self.release_after_stage = settings.release_models_after_stage
        self._devices: list[GPUInfo] | None = None
        self._loaded: dict[str, _LoadedModel] = {}
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(self.model_slots)

    # -- detection ---------------------------------------------------------
    def detect(self, refresh: bool = False) -> list[GPUInfo]:
        if not self.enabled:
            return []
        if self._devices is not None and not refresh:
            return self._devices
        if self.mock:
            self._devices = [
                GPUInfo(
                    index=0,
                    name="Mock GPU (MOCK_MODE, no real model loaded)",
                    total_memory_mb=24576,
                    used_memory_mb=0,
                    free_memory_mb=24576,
                )
            ]
            return self._devices
        devices: list[GPUInfo] = []
        try:
            devices = _detect_with_pynvml()
        except Exception as exc:
            logger.debug("pynvml detection failed", extra={"error": str(exc)})
            try:
                devices = _detect_with_torch()
            except Exception as torch_exc:
                logger.debug("torch GPU detection failed", extra={"error": str(torch_exc)})
        self._devices = devices
        if not devices:
            logger.warning("no GPU detected - GPU model stages will fail unless MOCK_MODE=true")
        return devices

    @property
    def available(self) -> bool:
        return bool(self.detect())

    def primary_device(self) -> GPUInfo | None:
        devices = self.detect()
        return devices[0] if devices else None

    # -- model slots -------------------------------------------------------
    @contextlib.asynccontextmanager
    async def model_slot(
        self,
        name: str,
        *,
        unload: Callable[[], None] | None = None,
        estimated_vram_mb: int = 0,
    ) -> AsyncIterator[None]:
        """Exclusively load one heavy model for the duration of a stage.

        Blocks while all slots are busy; evicts the least recently loaded
        model when necessary so that two heavy models are never resident
        (with the default of one slot).
        """
        async with self._semaphore:
            async with self._lock:
                if self.memory_limit_mb and estimated_vram_mb > self.memory_limit_mb:
                    raise GPUError(
                        f"model {name!r} needs ~{estimated_vram_mb} MB but GPU_MEMORY_LIMIT_MB="
                        f"{self.memory_limit_mb}"
                    )
                device = self.primary_device()
                if (
                    device is not None
                    and not self.mock
                    and estimated_vram_mb
                    and device.free_memory_mb < estimated_vram_mb
                ):
                    raise GPUError(
                        f"insufficient GPU memory for {name!r}: need ~{estimated_vram_mb} MB, "
                        f"free {device.free_memory_mb} MB on {device.name}"
                    )
                while len(self._loaded) >= self.model_slots and self._loaded:
                    oldest = next(iter(self._loaded))
                    self._evict_locked(oldest)
                self._loaded[name] = _LoadedModel(name=name, unload=unload, estimated_vram_mb=estimated_vram_mb)
                logger.info(
                    "model slot acquired",
                    extra={"model": name, "loaded": sorted(self._loaded), "mock": self.mock},
                )
            try:
                yield
            finally:
                async with self._lock:
                    if self.release_after_stage:
                        self._evict_locked(name)
                    logger.info("model slot released", extra={"model": name, "loaded": sorted(self._loaded)})

    def _evict_locked(self, name: str) -> None:
        model = self._loaded.pop(name, None)
        if model is None:
            return
        if model.unload is not None:
            try:
                model.unload()
            except Exception:
                logger.exception("model unload failed", extra={"model": name})
        self._empty_cuda_cache()
        logger.info("model unloaded", extra={"model": name})

    async def unload_all(self) -> None:
        async with self._lock:
            for name in list(self._loaded):
                self._evict_locked(name)

    @staticmethod
    def _empty_cuda_cache() -> None:
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
        except Exception:
            pass

    # -- reporting ---------------------------------------------------------
    def snapshot(self) -> GPUSnapshot:
        devices = [device.as_dict() for device in self.detect()]
        cpu_percent = None
        memory_percent = None
        try:
            import psutil

            cpu_percent = psutil.cpu_percent(interval=None)
            memory_percent = psutil.virtual_memory().percent
        except Exception:
            pass
        return GPUSnapshot(
            available=bool(devices),
            mock=self.mock,
            devices=devices,
            loaded_models=sorted(self._loaded),
            model_slots=self.model_slots,
            memory_limit_mb=self.memory_limit_mb,
            release_after_stage=self.release_after_stage,
            cpu_percent=cpu_percent,
            memory_percent=memory_percent,
        )

    def nvidia_smi_summary(self) -> str | None:
        """Small human readable summary, used in logs and /gpu."""
        try:
            output = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            return output.stdout.strip() or None
        except Exception:
            return None
