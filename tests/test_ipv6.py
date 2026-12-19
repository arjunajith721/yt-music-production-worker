"""End-to-end check that the API is reachable over IPv6.

SaladCloud's Container Gateway connects to containers over IPv6, so the
server must bind an IPv6 address. This test boots a real uvicorn server on
``::1`` and talks HTTP to it over IPv6.
"""

from __future__ import annotations

import socket
import threading
import time

import httpx
import pytest
import uvicorn

from app.main import create_app

from .conftest import make_settings


def _ipv6_loopback_available() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as sock:
            sock.bind(("::1", 0))
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _ipv6_loopback_available(), reason="IPv6 loopback unavailable")
def test_api_serves_ipv6_and_keeps_auth(tmp_path):
    app = create_app(make_settings(tmp_path))
    server = uvicorn.Server(uvicorn.Config(app, host="::1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 15
        while not server.started and time.time() < deadline:
            time.sleep(0.02)
        assert server.started, "uvicorn did not start"
        port = server.servers[0].sockets[0].getsockname()[1]
        base = f"http://[::1]:{port}"

        health = httpx.get(f"{base}/health", timeout=5, trust_env=False)
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        # everything else stays protected
        protected = httpx.get(f"{base}/gpu", timeout=5, trust_env=False)
        assert protected.status_code == 401
        authorized = httpx.get(
            f"{base}/gpu", timeout=5, trust_env=False, headers={"X-API-Key": "test-key"}
        )
        assert authorized.status_code == 200
    finally:
        server.should_exit = True
        thread.join(timeout=10)
