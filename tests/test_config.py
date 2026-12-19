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
