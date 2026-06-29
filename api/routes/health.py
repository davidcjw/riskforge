"""Health and readiness probes.

``/health`` is liveness (the process is up). ``/ready`` is readiness — it checks
the downstream dependencies the API needs (Temporal, Redis, DynamoDB) and returns
503 if any is unavailable, so an orchestrator won't route traffic to a gateway
that can't actually serve.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, Response

from api.models import HealthResponse, ReadyResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


async def _temporal_ok(request: Request) -> bool:
    try:
        await request.app.state.client.service_client.check_health()
        return True
    except Exception:
        return False


@router.get("/ready", response_model=ReadyResponse)
async def ready(request: Request, response: Response) -> ReadyResponse:
    checks = {
        "temporal": await _temporal_ok(request),
        "redis": await request.app.state.working_memory.ping(),
        "dynamodb": await request.app.state.episodic_memory.ping(),
    }
    all_ok = all(checks.values())
    if not all_ok:
        response.status_code = 503
    return ReadyResponse(status="ready" if all_ok else "degraded", checks=checks)
