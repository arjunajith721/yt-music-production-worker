"""FastAPI application factory and entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api.routes import protected_router, public_router
from .config import Settings
from .logging_setup import configure_logging
from .runtime import Runtime


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        runtime = Runtime(settings)
        app.state.runtime = runtime
        await runtime.startup(role="api")
        try:
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(
        title="yt-music-production-worker",
        version=settings.app_version,
        description=(
            "GPU worker that produces short YouTube music videos with ACE-Step, Blender, "
            "optional Wan 2.2 clips and FFmpeg assembly."
        ),
        lifespan=lifespan,
    )
    app.include_router(public_router)
    app.include_router(protected_router)
    return app


def main() -> None:
    import uvicorn

    settings = Settings()
    uvicorn.run(
        "app.main:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_config=None,
    )


if __name__ == "__main__":
    main()
