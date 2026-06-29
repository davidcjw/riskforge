"""Memory activities — the Workflow's only door to Redis and DynamoDB.

Working memory (Redis) holds run-scoped intermediate results; episodic memory
(DynamoDB) holds durable completed reports and the dead-letter queue. The clients
are process singletons (one connection per worker). Timestamps are stamped here
(an activity), never in Workflow code, to preserve determinism.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from temporalio import activity

from activities.common import bind_log_context
from api.models import RiskReport
from config import get_settings
from memory.episodic_memory import EpisodicMemory
from memory.working_memory import WorkingMemory
from observability.logging import get_logger

log = get_logger("riskforge.memory_activity")

_working: WorkingMemory | None = None
_episodic: EpisodicMemory | None = None


def working_memory() -> WorkingMemory:
    global _working
    if _working is None:
        _working = WorkingMemory(get_settings().redis_url)
    return _working


def episodic_memory() -> EpisodicMemory:
    global _episodic
    if _episodic is None:
        _episodic = EpisodicMemory(get_settings())
    return _episodic


@activity.defn
async def working_memory_write(
    workflow_id: str, field: str, value: dict[str, Any]
) -> None:
    """Write an agent's partial result to the run's Redis scratchpad."""
    bind_log_context()
    await working_memory().write(workflow_id, field, value)
    log.debug("working_memory_write", field=field)


@activity.defn
async def working_memory_read_all(workflow_id: str) -> dict[str, Any]:
    """Read the whole run scratchpad (used for inspection / debugging)."""
    bind_log_context()
    return await working_memory().read_all(workflow_id)


@activity.defn
async def fetch_recent_reports(ticker: str, limit: int) -> list[RiskReport]:
    """Episodic memory: last ``limit`` reports for this ticker (newest first)."""
    bind_log_context(ticker)
    activity.heartbeat("fetch_recent_reports")
    try:
        return await episodic_memory().recent_reports(ticker, limit)
    except Exception as exc:  # noqa: BLE001 — history is best-effort context
        log.warning("recent_reports_failed", error=str(exc))
        return []


@activity.defn
async def persist_report(report: RiskReport, report_id: str) -> RiskReport:
    """Durably persist a completed report (idempotent on ``report_id``).

    Stamps the timestamp here (outside the Workflow) and returns the stamped
    report so it becomes the Workflow's result.
    """
    bind_log_context(report.ticker)
    activity.heartbeat("persist_report")
    stamped = report.model_copy(
        update={"timestamp": datetime.now(UTC).isoformat()}
    )
    await episodic_memory().put_report(stamped, report_id)
    log.info("report_persisted", report_id=report_id, risk_score=stamped.risk_score)
    return stamped


@activity.defn
async def write_dlq(workflow_id: str, reason: str, state: dict[str, Any]) -> None:
    """Dead-letter a terminally-failed workflow: reason + last-known state."""
    bind_log_context()
    ts = datetime.now(UTC).isoformat()
    try:
        await episodic_memory().put_dlq(workflow_id, ts, reason, state)
        log.error("workflow_dead_lettered", reason=reason)
    except Exception as exc:  # noqa: BLE001 — never let DLQ failure mask the cause
        log.error("dlq_write_failed", error=str(exc), original_reason=reason)
