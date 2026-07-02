"""Portfolio analysis endpoints.

* ``POST /analysis``            — start a RiskWorkflow, return its id immediately.
* ``GET  /analysis/{id}``       — status + live progress (query) + result.
* ``POST /analysis/{id}/cancel``— send the cancel signal.

The API is thin: it starts/queries/signals Temporal and never blocks on the
analysis itself.
"""

from __future__ import annotations

import uuid
from datetime import timedelta

from fastapi import APIRouter, Depends, HTTPException, Request
from temporalio.client import WorkflowExecutionStatus
from temporalio.service import RPCError, RPCStatusCode

from api.auth import require_api_key
from api.models import (
    AnalysisRequest,
    AnalysisStartResponse,
    AnalysisStatusResponse,
    CancelResponse,
    PortfolioPosition,
    Progress,
)
from config import TASK_QUEUE
from observability.logging import get_logger
from observability.metrics import analysis_total
from workflows.risk_workflow import RiskWorkflow

router = APIRouter(tags=["analysis"])
log = get_logger("riskforge.api.portfolio")

_TERMINAL_OK = WorkflowExecutionStatus.COMPLETED


def _map_status(status: WorkflowExecutionStatus | None) -> str:
    if status == WorkflowExecutionStatus.RUNNING:
        return "running"
    if status == WorkflowExecutionStatus.COMPLETED:
        return "completed"
    return "failed"


@router.post(
    "/analysis",
    response_model=AnalysisStartResponse,
    status_code=202,
    dependencies=[Depends(require_api_key)],
)
async def start_analysis(
    req: AnalysisRequest, request: Request
) -> AnalysisStartResponse:
    position = PortfolioPosition(
        ticker=req.ticker,
        size=req.size,
        currency=req.currency,
        session_id=req.session_id or str(uuid.uuid4()),
    )
    workflow_id = f"risk-{position.ticker}-{uuid.uuid4().hex[:8]}"
    await request.app.state.client.start_workflow(
        RiskWorkflow.run,
        position,
        id=workflow_id,
        task_queue=TASK_QUEUE,
    )
    analysis_total.labels(status="started").inc()
    log.info("analysis_started", workflow_id=workflow_id, ticker=position.ticker)
    return AnalysisStartResponse(workflow_id=workflow_id)


@router.get("/analysis/{workflow_id}", response_model=AnalysisStatusResponse)
async def get_analysis(workflow_id: str, request: Request) -> AnalysisStatusResponse:
    handle = request.app.state.client.get_workflow_handle(workflow_id)
    try:
        desc = await handle.describe()
    except RPCError as exc:
        if exc.status == RPCStatusCode.NOT_FOUND:
            raise HTTPException(status_code=404, detail="workflow not found") from exc
        raise

    status = _map_status(desc.status)

    # Progress query works on running and closed workflows (history replay).
    # A short RPC timeout keeps the endpoint responsive even when no worker is
    # available to answer the query (e.g. mid crash-recovery) — we fall back to
    # the default progress and still report the server-side status.
    try:
        progress = await handle.query(
            RiskWorkflow.progress, rpc_timeout=timedelta(seconds=2)
        )
    except Exception:  # noqa: BLE001 — query races a just-started or worker-down wf
        progress = Progress()

    result = None
    if desc.status == _TERMINAL_OK:
        result = await handle.result()

    return AnalysisStatusResponse(
        workflow_id=workflow_id, status=status, progress=progress, result=result
    )


@router.post(
    "/analysis/{workflow_id}/cancel",
    response_model=CancelResponse,
    dependencies=[Depends(require_api_key)],
)
async def cancel_analysis(workflow_id: str, request: Request) -> CancelResponse:
    handle = request.app.state.client.get_workflow_handle(workflow_id)
    try:
        await handle.signal(RiskWorkflow.cancel)
    except RPCError as exc:
        if exc.status == RPCStatusCode.NOT_FOUND:
            raise HTTPException(status_code=404, detail="workflow not found") from exc
        raise
    log.info("cancel_requested", workflow_id=workflow_id)
    return CancelResponse(workflow_id=workflow_id)
