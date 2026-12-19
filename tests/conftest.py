"""Shared fixtures for the test suite."""

from __future__ import annotations

import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import Settings


def make_settings(tmp_path: Path, **overrides) -> Settings:
    values = {
        "app_env": "test",
        "api_key": "test-key",
        "data_dir": tmp_path / "data",
        "mock_mode": True,
        "worker_mode": "disabled",
        "storage_backend": "local",
        "redis_url": "",
        "log_level": "WARNING",
        "log_json": False,
        "max_assets_per_job": 8,
    }
    values.update(overrides)
    return Settings(_env_file=None, **values)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def client(settings: Settings):
    from app.main import create_app

    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"X-API-Key": "test-key"}


@pytest.fixture
def job_payload() -> dict:
    return {
        "title": "Moonlight over Kerala",
        "prompt": "warm cinematic intro with soft strings",
        "genre": "melodic pop",
        "language": "ml",
        "duration_seconds": 30,
        "lyrics": "കടലിന്റെ അലയിൽ\nനിലാവിന്റെ വെളിച്ചത്തിൽ",
        "resolution": "1080p",
        "fps": 24,
        "subtitles": True,
        "shots": 2,
    }


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, *args):
        return


@pytest.fixture
def http_asset_server(tmp_path: Path):
    served = tmp_path / "served"
    served.mkdir()
    (served / "clip.bin").write_bytes(b"asset-bytes" * 256)
    handler = functools.partial(_QuietHandler, directory=str(served))
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=5)
