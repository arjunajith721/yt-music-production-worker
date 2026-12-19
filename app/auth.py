"""API key authentication dependency."""

from __future__ import annotations

import hmac

from fastapi import HTTPException, Request, status

from .config import Settings


def get_runtime_settings(request: Request) -> Settings:
    return request.app.state.runtime.settings


def _extract_key(request: Request, header_name: str) -> str | None:
    key = request.headers.get(header_name)
    if key:
        return key
    authorization = request.headers.get("Authorization", "")
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() == "bearer" and token:
        return token
    return None


async def require_api_key(request: Request) -> None:
    """FastAPI dependency enforcing the configured API key.

    If no API key is configured (development / test only) authentication is
    disabled; production startup refuses to run without a key.
    """
    settings: Settings = get_runtime_settings(request)
    if not settings.api_key:
        return
    provided = _extract_key(request, settings.api_key_header)
    if not provided or not hmac.compare_digest(provided, settings.api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
