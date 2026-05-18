"""
Authentication dependency for BidComply API.

Uses X-API-Key header checked against BIDCOMPLY_API_KEY env var.
- If BIDCOMPLY_API_KEY is not set and DEV_MODE=true  → bypass with warning (local dev only)
- If BIDCOMPLY_API_KEY is not set and DEV_MODE=false → reject ALL requests (403)
- If BIDCOMPLY_API_KEY is set                        → enforce key match

Security notes:
  B1:  DEV_MODE defaults to 'false' — production is secure without any .env changes.
  B15: Key comparison uses hmac.compare_digest to prevent timing-oracle attacks.
"""

import os
import hmac
import logging
from fastapi import Security, HTTPException, status  # type: ignore
from fastapi.security import APIKeyHeader  # type: ignore

logger = logging.getLogger("bidcomply.auth")

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_api_key(api_key: str = Security(_api_key_header)) -> None:
    """
    FastAPI dependency — enforces X-API-Key on protected endpoints.
    Reads env vars dynamically so test overrides and runtime .env changes take effect.
    """
    # Read dynamically — NOT cached at import time — so test env overrides work.
    configured_key = os.getenv("BIDCOMPLY_API_KEY", "")
    # B1 fix: default is 'false' — production must explicitly opt in to dev mode.
    dev_mode = os.getenv("DEV_MODE", "false").strip().lower() in ("true", "1", "yes")

    if not configured_key:
        if dev_mode:
            logger.warning(
                "Auth bypassed (DEV_MODE=true, BIDCOMPLY_API_KEY not set). "
                "Set BIDCOMPLY_API_KEY in .env before production deployment."
            )
            return
        else:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Server not configured with an API key. Contact administrator.",
            )

    # B15 fix: timing-safe comparison prevents oracle attacks on the key value.
    if not hmac.compare_digest(api_key or "", configured_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing X-API-Key header.",
        )
