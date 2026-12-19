import pytest
from pydantic import ValidationError

from app.config import Settings


def test_default_host_is_ipv6():
    # SaladCloud's Container Gateway requires IPv6 connectivity.
    assert Settings(_env_file=None, app_env="test").host == "::"


def test_production_requires_api_key(tmp_path):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env="production", data_dir=tmp_path / "data")
    settings = Settings(_env_file=None, app_env="production", api_key="secret", data_dir=tmp_path / "data")
    assert settings.api_key == "secret"


def test_s3_backend_requires_bucket(tmp_path):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env="test", storage_backend="s3", data_dir=tmp_path / "data")


def test_r2_requires_endpoint_credentials(tmp_path):
    base = {
        "_env_file": None,
        "app_env": "test",
        "data_dir": tmp_path / "data",
        "storage_backend": "s3",
        "s3_bucket": "yt-music",
        "s3_region": "auto",
    }
    # Without a custom endpoint, credentials may come from an instance role.
    assert Settings(**base).s3_bucket == "yt-music"
    with pytest.raises(ValidationError, match="S3_ENDPOINT_URL must be an http"):
        Settings(**base, s3_endpoint_url="account123.r2.cloudflarestorage.com")
    with pytest.raises(ValidationError, match="S3_ACCESS_KEY_ID"):
        Settings(**base, s3_endpoint_url="https://account123.r2.cloudflarestorage.com")
    with pytest.raises(ValidationError, match="S3_SECRET_ACCESS_KEY"):
        Settings(**base, s3_endpoint_url="https://account123.r2.cloudflarestorage.com", s3_access_key_id="k")
    ok = Settings(
        **base,
        s3_endpoint_url="https://account123.r2.cloudflarestorage.com",
        s3_access_key_id="k",
        s3_secret_access_key="s",
    )
    assert ok.s3_region == "auto"


def test_hf_cache_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("MODELS_DIR", raising=False)
    settings = Settings(_env_file=None, app_env="test", data_dir=tmp_path / "data")
    assert settings.effective_hf_home == tmp_path / "data" / "models" / "huggingface"
    explicit = Settings(_env_file=None, app_env="test", data_dir=tmp_path / "data", hf_home=tmp_path / "hf")
    assert explicit.effective_hf_home == tmp_path / "hf"
    empty = Settings(_env_file=None, app_env="test", data_dir=tmp_path / "data", hf_home="")
    assert empty.effective_hf_home == tmp_path / "data" / "models" / "huggingface"


def test_effective_models_dir(tmp_path):
    settings = Settings(_env_file=None, app_env="test", data_dir=tmp_path / "data")
    assert settings.effective_models_dir == tmp_path / "data" / "models"
    custom = Settings(_env_file=None, app_env="test", data_dir=tmp_path / "data", models_dir=tmp_path / "m")
    assert custom.effective_models_dir == tmp_path / "m"
    # an empty MODELS_DIR= in .env falls back to the default
    empty = Settings(_env_file=None, app_env="test", data_dir=tmp_path / "data", models_dir="")
    assert empty.effective_models_dir == tmp_path / "data" / "models"


def test_worker_concurrency_bounds(tmp_path):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, app_env="test", data_dir=tmp_path, worker_concurrency=0)
