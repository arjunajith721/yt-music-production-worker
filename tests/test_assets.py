
import pytest

from app.pipeline.assets import AssetError, asset_filename, download_asset, validate_asset_url


async def test_private_hosts_blocked(settings, http_asset_server):
    with pytest.raises(AssetError, match="private"):
        await validate_asset_url(f"{http_asset_server}/clip.bin", settings)


async def test_private_hosts_allowed_in_dev(settings, http_asset_server, tmp_path):
    dev_settings = settings.model_copy(update={"allow_private_asset_hosts": True})
    await validate_asset_url(f"{http_asset_server}/clip.bin", dev_settings)
    destination = tmp_path / "downloads" / "clip.bin"
    size = await download_asset(f"{http_asset_server}/clip.bin", destination, dev_settings)
    assert destination.is_file()
    assert size == destination.stat().st_size == len(b"asset-bytes" * 256)


async def test_size_limit_enforced(settings, http_asset_server, tmp_path):
    dev_settings = settings.model_copy(update={"allow_private_asset_hosts": True})
    with pytest.raises(AssetError, match="MAX_ASSET_BYTES"):
        await download_asset(
            f"{http_asset_server}/clip.bin", tmp_path / "big.bin", dev_settings, max_bytes=100
        )


async def test_file_urls_require_dev_flag(settings, tmp_path):
    source = tmp_path / "local.wav"
    source.write_bytes(b"RIFF" + b"0" * 64)
    url = source.as_uri()
    with pytest.raises(AssetError, match="file://"):
        await download_asset(url, tmp_path / "out.wav", settings)
    dev_settings = settings.model_copy(update={"allow_local_asset_paths": True})
    await download_asset(url, tmp_path / "out.wav", dev_settings)
    assert (tmp_path / "out.wav").read_bytes() == source.read_bytes()


async def test_bad_scheme_rejected(settings):
    with pytest.raises(AssetError):
        await validate_asset_url("ftp://example.com/x.fbx", settings)


def test_asset_filename_sanitized():
    assert asset_filename("https://example.com/files/hero.fbx", None, "character_fbx") == "hero.fbx"
    assert asset_filename("https://example.com/files/../../x.fbx", None, "character_fbx") == "x.fbx"
    assert asset_filename("https://example.com/", "my file?.fbx", "character_fbx") == "my_file_.fbx"
    assert asset_filename("https://example.com/", None, "environment") == "environment"
