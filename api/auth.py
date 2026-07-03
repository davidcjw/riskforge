"""Shared-secret authentication for mutating / trigger API routes.

The read and health surface (``GET /analysis/{id}``, ``/health``, ``/ready``,
``/metrics``) stays open. Any route that *triggers work* or *writes state* —
starting or cancelling an analysis, and (once that work lands) syncing or
running a portfolio — requires a shared secret in the ``x-api-key`` request
header matching ``RISKFORGE_API_KEY``.

Fail-closed by default: if ``RISKFORGE_API_KEY`` is unset the mutating routes
reject every request (503) rather than silently running unauthenticated. Local
development that relied on the old open behaviour can opt back in explicitly with
``RISKFORGE_ALLOW_UNAUTH=1`` — never set that in a deployed/public environment.

Usage — attach as a route dependency on each mutating route::

    @router.post("/analysis", dependencies=[Depends(require_api_key)])
"""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException, status

from config import get_settings


async def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    """Reject the request unless a valid ``x-api-key`` header is present.

    * ``RISKFORGE_API_KEY`` set   → header must match it (constant-time), else 401.
    * ``RISKFORGE_API_KEY`` unset → 503 (fail closed), unless
      ``RISKFORGE_ALLOW_UNAUTH=1`` is set, which allows the request through for
      local development.
    """
    settings = get_settings()
    expected = settings.api_key

    if not expected:
        if settings.allow_unauth:
            return
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "RISKFORGE_API_KEY is not configured; set it to enable the "
                "mutating API, or set RISKFORGE_ALLOW_UNAUTH=1 for local dev."
            ),
        )

    if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid x-api-key header.",
        )
