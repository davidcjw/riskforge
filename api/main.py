"""FastAPI gateway — the synchronous front door to the asynchronous engine.

Responsibilities:
  * own a Temporal client (Pydantic data converter + tracing interceptor) used to
    start workflows, query progress, fetch results, and signal cancellation;
  * own Redis + DynamoDB handles purely for the readiness probe;
  * tag every request with a correlation id (bound into structlog and echoed in
    the response header) so a request can be traced across processes;
  * expose Prometheus metrics for the API process.

The API never runs analysis logic itself — it hands off to Temporal and reports
status. That separation is the whole point: the gateway can restart without
affecting in-flight analyses.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter

from api.routes import health, portfolio
from config import get_settings
from memory.episodic_memory import EpisodicMemory
from memory.working_memory import WorkingMemory
from observability.logging import bind, clear, configure_logging, get_logger
from observability.tracing import configure_tracing, temporal_interceptor

log = get_logger("riskforge.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.is_production)
    configure_tracing("riskforge-api")

    app.state.client = await Client.connect(
        settings.temporal_host,
        namespace=settings.temporal_namespace,
        data_converter=pydantic_data_converter,
        interceptors=[temporal_interceptor()],
    )
    app.state.working_memory = WorkingMemory(settings.redis_url)
    app.state.episodic_memory = EpisodicMemory(settings)
    log.info("api_ready", temporal_host=settings.temporal_host)
    try:
        yield
    finally:
        log.info("api_shutdown")


app = FastAPI(title="RiskForge", version="1.0.0", lifespan=lifespan)
app.include_router(health.router)
app.include_router(portfolio.router)

_STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


@app.get("/", include_in_schema=False)
async def dashboard() -> FileResponse:
    """Serve the single-page risk console (same-origin → no CORS)."""
    return FileResponse(_STATIC_DIR / "index.html")


@app.middleware("http")
async def correlation_id_middleware(request: Request, call_next):
    """Bind a correlation id to the logging context for the life of the request."""
    correlation_id = request.headers.get("x-correlation-id") or str(uuid.uuid4())
    bind(correlation_id=correlation_id, path=request.url.path)
    try:
        response = await call_next(request)
    finally:
        clear()
    response.headers["x-correlation-id"] = correlation_id
    return response


@app.get("/metrics")
async def metrics() -> Response:
    """Prometheus metrics for the API process (the worker exposes its own)."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
