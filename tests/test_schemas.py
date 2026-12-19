from app.schemas import AssetSpec, JobRequest


def test_job_payload_valid(job_payload):
    request = JobRequest.model_validate(job_payload)
    assert request.duration_seconds == 30
    assert request.language == "ml"


def test_duration_bounds(job_payload):
    import pytest
    from pydantic import ValidationError

    for duration in (29, 181):
        with pytest.raises(ValidationError):
            JobRequest.model_validate({**job_payload, "duration_seconds": duration})
    assert JobRequest.model_validate({**job_payload, "duration_seconds": 120}).duration_seconds == 120


def test_language_pattern(job_payload):
    import pytest
    from pydantic import ValidationError

    assert JobRequest.model_validate({**job_payload, "language": "en-US"}).language == "en-US"
    with pytest.raises(ValidationError):
        JobRequest.model_validate({**job_payload, "language": "Malayalam!"})


def test_unknown_fields_rejected(job_payload):
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        JobRequest.model_validate({**job_payload, "surprise": True})


def test_asset_filename_must_be_plain():
    import pytest
    from pydantic import ValidationError

    assert AssetSpec(kind="character_fbx", url="https://example.com/a.fbx", filename="hero.fbx").filename == "hero.fbx"
    for bad in ("../hero.fbx", "dir/hero.fbx", "dir\\hero.fbx"):
        with pytest.raises(ValidationError):
            AssetSpec(kind="character_fbx", url="https://example.com/a.fbx", filename=bad)


def test_asset_url_scheme():
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        AssetSpec(kind="character_fbx", url="ftp://example.com/a.fbx")
