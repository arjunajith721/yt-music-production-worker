"""Input asset resolution: safe URL downloads with SSRF and size guards."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse
from urllib.request import url2pathname

import httpx

from ..config import Settings
from ..logging_setup import get_logger
from ..storage import safe_join, sanitize_filename

logger = get_logger(__name__)

MAX_REDIRECTS = 5


class AssetError(RuntimeError):
    pass


@dataclass
class DownloadedAsset:
    kind: str
    url: str
    path: Path
    size_bytes: int


def _is_public_ip(address: str) -> bool:
    ip = ipaddress.ip_address(address)
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


async def validate_asset_url(url: str, settings: Settings) -> None:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme == "file":
        if not settings.allow_local_asset_paths:
            raise AssetError("file:// asset URLs are disabled (set ALLOW_LOCAL_ASSET_PATHS=true for local dev)")
        if not parsed.path:
            raise AssetError("file:// URL without a path")
        return
    if scheme not in ("http", "https"):
        raise AssetError(f"unsupported asset URL scheme: {scheme!r}")
    if not parsed.hostname:
        raise AssetError("asset URL has no host")
    if settings.allow_private_asset_hosts:
        return
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
        infos = await asyncio.to_thread(socket.getaddrinfo, parsed.hostname, port)
    except socket.gaierror as exc:
        raise AssetError(f"cannot resolve asset host {parsed.hostname!r}: {exc}") from exc
    addresses = {info[4][0] for info in infos}
    if not addresses:
        raise AssetError(f"asset host {parsed.hostname!r} resolved to no addresses")
    blocked = [addr for addr in addresses if not _is_public_ip(addr)]
    if blocked:
        raise AssetError(
            f"asset host {parsed.hostname!r} resolves to a private/reserved address ({blocked[0]}); "
            "refusing to download (set ALLOW_PRIVATE_ASSET_HOSTS=true for local dev)"
        )


def asset_filename(url: str, requested: str | None, kind: str) -> str:
    if requested:
        return sanitize_filename(requested, fallback=kind)
    name = unquote(Path(urlparse(url).path).name)
    return sanitize_filename(name, fallback=kind)


async def download_asset(
    url: str,
    destination: Path,
    settings: Settings,
    *,
    max_bytes: int | None = None,
) -> int:
    """Download ``url`` to ``destination``; returns the file size in bytes."""
    max_bytes = max_bytes or settings.max_asset_bytes
    parsed = urlparse(url)
    if parsed.scheme.lower() == "file":
        await validate_asset_url(url, settings)
        source = Path(url2pathname(unquote(parsed.path)))
        if not source.is_file():
            raise AssetError(f"local asset not found: {source}")
        size = source.stat().st_size
        if size > max_bytes:
            raise AssetError(f"asset exceeds MAX_ASSET_BYTES ({size} > {max_bytes})")
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())
        return size

    current = url
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0), follow_redirects=False) as client:
        for _ in range(MAX_REDIRECTS + 1):
            await validate_asset_url(current, settings)
            async with client.stream("GET", current) as response:
                if response.status_code in (301, 302, 303, 307, 308):
                    location = response.headers.get("location")
                    if not location:
                        raise AssetError(f"redirect without location from {current}")
                    current = str(response.url.join(location))
                    continue
                if response.status_code != 200:
                    raise AssetError(f"asset download failed with HTTP {response.status_code}: {current}")
                declared = response.headers.get("content-length")
                if declared and int(declared) > max_bytes:
                    raise AssetError(f"asset exceeds MAX_ASSET_BYTES ({declared} > {max_bytes})")
                destination.parent.mkdir(parents=True, exist_ok=True)
                tmp = destination.with_suffix(destination.suffix + ".part")
                total = 0
                try:
                    with tmp.open("wb") as handle:
                        async for chunk in response.aiter_bytes(chunk_size=1 << 20):
                            total += len(chunk)
                            if total > max_bytes:
                                raise AssetError(f"asset exceeds MAX_ASSET_BYTES ({max_bytes})")
                            handle.write(chunk)
                    tmp.replace(destination)
                finally:
                    tmp.unlink(missing_ok=True)
                logger.info(
                    "asset downloaded",
                    extra={"url": current, "size_bytes": total, "destination": destination.name},
                )
                return total
    raise AssetError(f"too many redirects downloading {url}")


async def download_job_assets(
    assets: list, settings: Settings, assets_dir: Path
) -> list[DownloadedAsset]:
    if len(assets) > settings.max_assets_per_job:
        raise AssetError(f"too many assets: {len(assets)} > MAX_ASSETS_PER_JOB ({settings.max_assets_per_job})")
    downloaded: list[DownloadedAsset] = []
    used_names: set[str] = set()
    for asset in assets:
        filename = asset_filename(asset.url, asset.filename, asset.kind.value)
        stem, suffix = Path(filename).stem, Path(filename).suffix
        counter = 1
        while filename in used_names:
            filename = f"{stem}-{counter}{suffix}"
            counter += 1
        used_names.add(filename)
        destination = safe_join(assets_dir, filename)
        size = await download_asset(asset.url, destination, settings)
        downloaded.append(
            DownloadedAsset(kind=asset.kind.value, url=asset.url, path=destination, size_bytes=size)
        )
    return downloaded
