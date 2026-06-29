"""RiskWorkflow — the parent that orchestrates a full portfolio risk analysis.

Flow:
  1. Supervisor decomposes the position into three specialist tasks (degrades to
     a fixed decomposition if the LLM is down).
  2. Fetch prior reports for this ticker (episodic memory) — gated behind
     ``workflow.patched`` so the step can be added to a deployed workflow without
     breaking in-flight executions (versioning demo).
  3. Market + Sentiment specialists run **in parallel** as child workflows.
  4. The Scorer child runs once both are in (it consumes their output — the real
     data dependency, so it cannot be parallel with them).
  5. Persist the report idempotently to episodic memory and return it.

Durability: every step is a Temporal activity/child-workflow, so if the worker
crashes the workflow resumes from the last completed step on restart — that is
the headline guarantee this project exists to demonstrate.

Signals: ``cancel`` (cooperative — takes effect at the next stage boundary) and
``amend`` (best-effort update of the position). Query: ``progress`` exposes the
live stage map without interrupting execution.
"""

from __future__ import annotations

from temporalio import workflow
from temporalio.exceptions import ApplicationError

with workflow.unsafe.imports_passed_through():
    import asyncio

    from activities.llm_activities import decompose_position
    from activities.memory_activities import (
        fetch_recent_reports,
        persist_report,
        write_dlq,
    )
    from activities.metrics_activities import (
        record_analysis,
        record_workflow_end,
        record_workflow_start,
    )
    from agents import supervisor
    from api.models import (
        AgentResult,
        AgentType,
        PortfolioPosition,
        Progress,
        RiskReport,
        Stage,
    )
    from workflows.agent_workflow import AgentWorkflow
    from workflows.policies import (
        CHILD_RETRY,
        HEARTBEAT,
        LLM_RETRY,
        LLM_TIMEOUT,
        MEMORY_RETRY,
        MEMORY_TIMEOUT,
    )


class _Cancelled(ApplicationError):
    pass


@workflow.defn
class RiskWorkflow:
    def __init__(self) -> None:
        self._progress = Progress()
        self._cancelled = False
        self._position: PortfolioPosition | None = None

    # -------------------------------------------------------------- run/loop
    @workflow.run
    async def run(self, position: PortfolioPosition) -> RiskReport:
        self._position = position
        run_id = workflow.info().workflow_id

        await workflow.execute_activity(
            record_workflow_start,
            run_id,
            start_to_close_timeout=MEMORY_TIMEOUT,
            retry_policy=MEMORY_RETRY,
        )
        try:
            report = await self._pipeline(run_id)
        except Exception as exc:  # noqa: BLE001 — terminal: dead-letter then fail
            await self._dead_letter(run_id, exc)
            await self._safe_record("failed")
            await self._safe_end(run_id)
            raise
        await self._safe_record("degraded" if report.degraded else "completed")
        await self._safe_end(run_id)
        return report

    # --------------------------------------------------------------- pipeline
    async def _pipeline(self, run_id: str) -> RiskReport:
        assert self._position is not None
        position = self._position

        # 1. Supervisor decomposition (degrades to a fixed plan on failure).
        self._progress.supervisor = Stage.RUNNING
        try:
            tasks = await workflow.execute_activity(
                decompose_position,
                position,
                start_to_close_timeout=LLM_TIMEOUT,
                heartbeat_timeout=HEARTBEAT,
                retry_policy=LLM_RETRY,
            )
        except Exception:  # noqa: BLE001 — supervisor is degradable too
            tasks = supervisor.default_tasks(position)
        for t in tasks:
            t.context["run_id"] = run_id
        by_type = {t.agent_type: t for t in tasks}
        self._progress.supervisor = Stage.DONE
        self._raise_if_cancelled()

        # 2. Episodic history as scorer context (versioned step).
        history: list[RiskReport] = []
        if workflow.patched("episodic-context-v1"):
            history = await workflow.execute_activity(
                fetch_recent_reports,
                args=[position.ticker, 3],
                start_to_close_timeout=MEMORY_TIMEOUT,
                heartbeat_timeout=HEARTBEAT,
                retry_policy=MEMORY_RETRY,
            )

        # 3. Market + Sentiment in parallel (child workflows).
        self._progress.market = Stage.RUNNING
        self._progress.sentiment = Stage.RUNNING
        market_res, sentiment_res = await asyncio.gather(
            self._child(by_type[AgentType.MARKET], f"{run_id}-market"),
            self._child(by_type[AgentType.SENTIMENT], f"{run_id}-sentiment"),
        )
        self._progress.market = Stage.DONE
        self._progress.sentiment = Stage.DONE
        self._raise_if_cancelled()

        # 4. Scorer depends on both (cannot be parallel with them).
        self._progress.scorer = Stage.RUNNING
        scorer_task = by_type[AgentType.SCORER]
        scorer_task.context.update(
            {
                "run_id": run_id,
                "market": (market_res.market or {}).model_dump(mode="json")
                if market_res.market
                else {},
                "sentiment": (sentiment_res.sentiment or {}).model_dump(mode="json")
                if sentiment_res.sentiment
                else {},
                "history": [h.model_dump(mode="json") for h in history],
            }
        )
        scorer_res = await self._child(scorer_task, f"{run_id}-scorer")
        report = scorer_res.report
        assert report is not None
        self._progress.scorer = Stage.DONE

        # 5. Persist idempotently (keyed by run_id) and return the stamped report.
        report = report.model_copy(update={"session_id": position.session_id})
        report = await workflow.execute_activity(
            persist_report,
            args=[report, run_id],
            start_to_close_timeout=MEMORY_TIMEOUT,
            heartbeat_timeout=HEARTBEAT,
            retry_policy=MEMORY_RETRY,
        )
        return report

    async def _child(self, task, child_id: str) -> AgentResult:
        return await workflow.execute_child_workflow(
            AgentWorkflow.run,
            task,
            id=child_id,
            retry_policy=CHILD_RETRY,
        )

    # ------------------------------------------------------------- failure I/O
    async def _dead_letter(self, run_id: str, exc: Exception) -> None:
        reason = "cancelled" if isinstance(exc, _Cancelled) else f"error: {exc!r}"
        await workflow.execute_activity(
            write_dlq,
            args=[run_id, reason, self._progress.model_dump(mode="json")],
            start_to_close_timeout=MEMORY_TIMEOUT,
            retry_policy=MEMORY_RETRY,
        )

    async def _safe_record(self, status: str) -> None:
        try:
            await workflow.execute_activity(
                record_analysis,
                status,
                start_to_close_timeout=MEMORY_TIMEOUT,
                retry_policy=MEMORY_RETRY,
            )
        except Exception:  # noqa: BLE001 — metrics must never fail a workflow
            pass

    async def _safe_end(self, run_id: str) -> None:
        try:
            await workflow.execute_activity(
                record_workflow_end,
                run_id,
                start_to_close_timeout=MEMORY_TIMEOUT,
                retry_policy=MEMORY_RETRY,
            )
        except Exception:  # noqa: BLE001
            pass

    def _raise_if_cancelled(self) -> None:
        if self._cancelled:
            self._progress.cancelled = True
            raise _Cancelled("analysis cancelled by user", non_retryable=True)

    # -------------------------------------------------------------- signals/query
    @workflow.signal
    def cancel(self) -> None:
        """Request cancellation; honoured at the next stage boundary."""
        self._cancelled = True

    @workflow.signal
    def amend(self, position: PortfolioPosition) -> None:
        """Best-effort amendment of the position (applies to not-yet-started
        stages only)."""
        self._position = position

    @workflow.query
    def progress(self) -> Progress:
        """Live stage map; safe to call any time without interrupting the run."""
        return self._progress
