def test_health_is_public_and_reports_status(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "yt-music-production-worker"
    assert body["mock_mode"] is True
    assert body["worker_mode"] == "disabled"
    assert body["storage_backend"] == "local"
    assert body["queue_backend"] == "memory"
    assert isinstance(body["uptime_seconds"], float)
    assert body["gpu_available"] is True  # mock GPU device in MOCK_MODE


def test_health_does_not_require_api_key(client, auth_headers):
    assert client.get("/health").status_code == 200
    assert client.get("/health", headers=auth_headers).status_code == 200
