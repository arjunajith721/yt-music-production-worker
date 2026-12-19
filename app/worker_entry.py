"""Standalone worker entrypoint: ``python -m app.worker``."""

from __future__ import annotations

import asyncio
import signal

from .config import Settings
from .logging_setup import configure_logging, get_logger
from .runtime import Runtime

logger = get_logger(__name__)


async def run_worker() -> None:
    settings = Settings()
    configure_logging(settings.log_level, settings.log_json)
    runtime = Runtime(settings)
    await runtime.startup(role="worker")
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # Windows
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))
    try:
        await stop.wait()
    finally:
        await runtime.shutdown()


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
