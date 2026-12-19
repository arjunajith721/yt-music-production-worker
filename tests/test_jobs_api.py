def _create(client, headers, payload):
    response = client.post("/jobs", json=payload, headers=headers)
    assert response.status_code == 202, response.text
    return response.json()


def test_create_and_get_job(client, auth_headers, job_payload):
    created = _create(client, auth_headers, job_payload)
    assert created["status"] == "queued"
    assert created["mock"] is True
    job_id = created["job_id"]

    response = client.get(f"/jobs/{job_id}", headers=auth_headers)
    assert response.status_code == 200
    record = response.json()
    assert record["id"] == job_id
    assert record["request"]["title"] == job_payload["title"]
    assert record["status"] == "queued"


def test_get_unknown_job(client, auth_headers):
    assert client.get("/jobs/deadbeef", headers=auth_headers).status_code == 404


def test_jobs_require_auth(client, job_payload):
    assert client.post("/jobs", json=job_payload).status_code == 401
    assert client.get("/jobs/abc").status_code == 401


def test_result_conflicts_until_completed(client, auth_headers, job_payload):
    job_id = _create(client, auth_headers, job_payload)["job_id"]
    response = client.get(f"/jobs/{job_id}/result", headers=auth_headers)
    assert response.status_code == 409
    assert response.json()["detail"]["status"] == "queued"


def test_cancel_queued_job(client, auth_headers, job_payload):
    job_id = _create(client, auth_headers, job_payload)["job_id"]
    response = client.post(f"/jobs/{job_id}/cancel", headers=auth_headers)
    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"
    # cancelling a finished job is a conflict
    assert client.post(f"/jobs/{job_id}/cancel", headers=auth_headers).status_code == 409


def test_cancel_unknown_job(client, auth_headers):
    assert client.post("/jobs/nope/cancel", headers=auth_headers).status_code == 404


def test_invalid_payload_rejected(client, auth_headers, job_payload):
    assert client.post("/jobs", json={**job_payload, "duration_seconds": 5}, headers=auth_headers).status_code == 422
    assert client.post("/jobs", json={**job_payload, "title": ""}, headers=auth_headers).status_code == 422
    payload = {"title": "no title type", "duration_seconds": "abc"}
    assert client.post("/jobs", json=payload, headers=auth_headers).status_code == 422


def test_monetized_requires_license_acceptance(client, auth_headers, job_payload):
    response = client.post("/jobs", json={**job_payload, "monetized": True}, headers=auth_headers)
    assert response.status_code == 422
    assert "Monetized" in response.json()["detail"]


def test_wan_can_be_disabled(tmp_path, job_payload):
    from fastapi.testclient import TestClient

    from app.main import create_app

    from .conftest import make_settings

    app = create_app(make_settings(tmp_path, allow_wan=False))
    with TestClient(app) as client:
        response = client.post(
            "/jobs",
            json={**job_payload, "use_wan": True},
            headers={"X-API-Key": "test-key"},
        )
        assert response.status_code == 422


def test_artifact_download_unknown(client, auth_headers, job_payload):
    job_id = _create(client, auth_headers, job_payload)["job_id"]
    assert client.get(f"/jobs/{job_id}/artifacts/final.mp4", headers=auth_headers).status_code == 404
