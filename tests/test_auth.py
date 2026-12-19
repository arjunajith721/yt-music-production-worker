import pytest
from fastapi.testclient import TestClient

from app.main import create_app

from .conftest import make_settings


def test_gpu_requires_api_key(client):
    assert client.get("/gpu").status_code == 401


def test_gpu_rejects_wrong_key(client):
    assert client.get("/gpu", headers={"X-API-Key": "nope"}).status_code == 401


def test_gpu_accepts_api_key(client, auth_headers):
    response = client.get("/gpu", headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["mock"] is True
    assert body["model_slots"] >= 1


def test_gpu_accepts_bearer_token(client):
    response = client.get("/gpu", headers={"Authorization": "Bearer test-key"})
    assert response.status_code == 200


def test_auth_disabled_without_configured_key(tmp_path):
    app = create_app(make_settings(tmp_path, api_key=""))
    with TestClient(app) as client:
        assert client.get("/gpu").status_code == 200


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("get", "/gpu"),
        ("get", "/jobs/abc"),
        ("post", "/jobs/abc/cancel"),
        ("get", "/jobs/abc/result"),
        ("get", "/jobs/abc/artifacts/final.mp4"),
    ],
)
def test_every_non_health_endpoint_requires_auth(client, method, path):
    response = getattr(client, method)(path)
    assert response.status_code == 401
