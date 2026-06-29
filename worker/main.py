"""Temporal worker — hosts the workflows and activities.

Responsibilities at start-up:
  * configure structured logging + OpenTelemetry tracing,
  * ensure the DynamoDB tables exist (idempotent),
  * expose Prometheus metrics on the worker's port,
  * connect to Temporal with the **Pydantic data converter** (so our models are
    the wire format) and the tracing interceptor,
  * register every workflow + activity and poll the task queue.

Run: ``python -m worker.main`` (or via the ``worker`` docker-compose service).
"""

from __future__ import annotations

import asyncio

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Worker

from activities.llm_activities import (
    decompose_position,
    score_sentiment,
    simulate_headlines,
    summarize_market,
    synthesize_risk,
)
from activities.market_activities import fetch_market_data, fetch_news
from activities.memory_activities import (
    episodic_memory,
    fetch_recent_reports,
    persist_report,
    working_memory_read_all,
    working_memory_write,
    write_dlq,
)
from activities.metrics_activities import (
    record_analysis,
    record_workflow_end,
    record_workflow_start,
)
from config import TASK_QUEUE, get_settings
from observability.logging import configure_logging, get_logger
from observability.metrics import start_metrics_server
from observability.tracing import configure_tracing, temporal_interceptor
from workflows.agent_workflow import AgentWorkflow
from workflows.risk_workflow import RiskWorkflow

ACTIVITIES = [
    decompose_position,
    summarize_market,
    simulate_headlines,
    score_sentiment,
    synthesize_risk,
    fetch_market_data,
    fetch_news,
    working_memory_write,
    working_memory_read_all,
    fetch_recent_reports,
    persist_report,
    write_dlq,
    record_workflow_start,
    record_workflow_end,
    record_analysis,
]


async def _connect_with_retry(log) -> Client:
    settings = get_settings()
    delay = 1.0
    last_exc: Exception | None = None
    for attempt in range(30):
        try:
            return await Client.connect(
                settings.temporal_host,
                namespace=settings.temporal_namespace,
                data_converter=pydantic_data_converter,
                interceptors=[temporal_interceptor()],
            )
        except Exception as exc:  # noqa: BLE001 — Temporal boots slowly
            last_exc = exc
            log.info("temporal_not_ready", attempt=attempt + 1, error=str(exc))
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 10.0)
    raise RuntimeError(f"could not connect to Temporal: {last_exc}")


async def _ensure_tables_with_retry(log) -> None:
    delay = 1.0
    for attempt in range(30):
        try:
            await episodic_memory().ensure_tables()
            log.info("dynamodb_ready")
            return
        except Exception as exc:  # noqa: BLE001 — LocalStack boots slowly
            log.info("dynamodb_not_ready", attempt=attempt + 1, error=str(exc))
            await asyncio.sleep(delay)
            delay = min(delay * 1.5, 10.0)
    log.warning("dynamodb_unavailable", note="continuing; persistence will fail")


async def main() -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, json_logs=settings.is_production)
    configure_tracing("riskforge-worker")
    log = get_logger("riskforge.worker")

    start_metrics_server(settings.worker_metrics_port)
    log.info(
        "worker_starting",
        task_queue=TASK_QUEUE,
        llm_enabled=settings.llm_enabled,
        metrics_port=settings.worker_metrics_port,
    )

    await _ensure_tables_with_retry(log)
    client = await _connect_with_retry(log)

    worker = Worker(
        client,
        task_queue=TASK_QUEUE,
        workflows=[RiskWorkflow, AgentWorkflow],
        activities=ACTIVITIES,
    )
    log.info("worker_ready")
    await worker.run()


if __name__ == "__main__":
    asyncio.run(main())
