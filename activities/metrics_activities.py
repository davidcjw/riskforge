"""Tiny activities that record Prometheus metrics from the Workflow.

Workflow code can't touch the metrics registry directly (non-deterministic, and
it runs in a sandbox), so these activities are the bridge. They're cheap and
side-effect-only.
"""

from __future__ import annotations

from temporalio import activity

from observability.metrics import (
    analysis_total,
    mark_workflow_active,
    mark_workflow_inactive,
)


@activity.defn
async def record_workflow_start(workflow_id: str) -> None:
    """Mark a RiskWorkflow run active (idempotent on workflow_id)."""
    mark_workflow_active(workflow_id)


@activity.defn
async def record_workflow_end(workflow_id: str) -> None:
    """Mark a RiskWorkflow run finished (idempotent on workflow_id)."""
    mark_workflow_inactive(workflow_id)


@activity.defn
async def record_analysis(status: str) -> None:
    """Increment the terminal analysis counter (completed|failed|degraded)."""
    analysis_total.labels(status=status).inc()
