"""AgentWorkflow — one child workflow per specialist.

Each specialist runs as its own child workflow (own history, own retries) so the
fan-out is visible and independently durable in the Temporal UI. A child does the
right sequence of activities for its agent type, degrades gracefully when the LLM
is unavailable or fails, and writes its partial result to the run's Redis
scratchpad (best-effort — the parent passes results to the scorer via arguments,
which are the authoritative source).
"""

from __future__ import annotations

from temporalio import workflow
from temporalio.exceptions import ActivityError, ApplicationError

with workflow.unsafe.imports_passed_through():
    from activities.llm_activities import (
        score_sentiment,
        simulate_headlines,
        summarize_market,
        synthesize_risk,
    )
    from activities.market_activities import fetch_market_data, fetch_news
    from activities.memory_activities import working_memory_write
    from agents import market_analyst, risk_scorer, sentiment_analyst
    from api.models import (
        AgentResult,
        AgentTask,
        AgentType,
        MarketAnalysis,
        RiskReport,
        SentimentAnalysis,
    )
    from workflows.policies import (
        HEARTBEAT,
        LLM_RETRY,
        LLM_TIMEOUT,
        MARKET_RETRY,
        MARKET_TIMEOUT,
        MEMORY_RETRY,
        MEMORY_TIMEOUT,
    )


@workflow.defn
class AgentWorkflow:
    @workflow.run
    async def run(self, task: AgentTask) -> AgentResult:
        if task.agent_type == AgentType.MARKET:
            return await self._market(task)
        if task.agent_type == AgentType.SENTIMENT:
            return await self._sentiment(task)
        if task.agent_type == AgentType.SCORER:
            return await self._scorer(task)
        raise ApplicationError(
            f"unknown agent type: {task.agent_type}", non_retryable=True
        )

    # ----------------------------------------------------------------- market
    async def _market(self, task: AgentTask) -> AgentResult:
        data = await workflow.execute_activity(
            fetch_market_data,
            task.ticker,
            start_to_close_timeout=MARKET_TIMEOUT,
            heartbeat_timeout=HEARTBEAT,
            retry_policy=MARKET_RETRY,
        )
        focus = str(task.context.get("focus", ""))
        degraded, reason = False, None
        try:
            analysis = await workflow.execute_activity(
                summarize_market,
                args=[data, focus],
                start_to_close_timeout=LLM_TIMEOUT,
                heartbeat_timeout=HEARTBEAT,
                retry_policy=LLM_RETRY,
            )
        except ActivityError:
            analysis = market_analyst.degraded_market(data)
            degraded, reason = True, "llm_unavailable"
        await self._scratch(task, "market", analysis)
        return AgentResult(
            agent_type=AgentType.MARKET,
            market=analysis,
            degraded=degraded or data.data_gap,
            reason=reason or ("data_gap" if data.data_gap else None),
        )

    # -------------------------------------------------------------- sentiment
    async def _sentiment(self, task: AgentTask) -> AgentResult:
        focus = str(task.context.get("focus", ""))
        news = await workflow.execute_activity(
            fetch_news,
            task.ticker,
            start_to_close_timeout=MARKET_TIMEOUT,
            heartbeat_timeout=HEARTBEAT,
            retry_policy=MARKET_RETRY,
        )
        headlines = news.headlines
        source = news.source

        # No real news → try LLM-simulated (clearly labelled) headlines.
        if not headlines:
            try:
                headlines = await workflow.execute_activity(
                    simulate_headlines,
                    task.ticker,
                    start_to_close_timeout=LLM_TIMEOUT,
                    heartbeat_timeout=HEARTBEAT,
                    retry_policy=LLM_RETRY,
                )
                source = "simulated" if headlines else "none"
            except ActivityError:
                headlines = []

        degraded, reason = False, None
        if headlines:
            try:
                analysis = await workflow.execute_activity(
                    score_sentiment,
                    args=[task.ticker, headlines, source, focus],
                    start_to_close_timeout=LLM_TIMEOUT,
                    heartbeat_timeout=HEARTBEAT,
                    retry_policy=LLM_RETRY,
                )
            except ActivityError:
                analysis = sentiment_analyst.degraded_sentiment()
                degraded, reason = True, "llm_unavailable"
        else:
            analysis = sentiment_analyst.degraded_sentiment()
            degraded, reason = True, "no_news_available"

        await self._scratch(task, "sentiment", analysis)
        return AgentResult(
            agent_type=AgentType.SENTIMENT,
            sentiment=analysis,
            degraded=degraded,
            reason=reason,
        )

    # ----------------------------------------------------------------- scorer
    async def _scorer(self, task: AgentTask) -> AgentResult:
        market = MarketAnalysis.model_validate(task.context["market"])
        sentiment = SentimentAnalysis.model_validate(task.context["sentiment"])
        history = [
            RiskReport.model_validate(h) for h in task.context.get("history", [])
        ]
        try:
            report = await workflow.execute_activity(
                synthesize_risk,
                args=[task.ticker, market, sentiment, history],
                start_to_close_timeout=LLM_TIMEOUT,
                heartbeat_timeout=HEARTBEAT,
                retry_policy=LLM_RETRY,
            )
        except ActivityError:
            report = risk_scorer.degraded_report(
                task.ticker, market, sentiment, "llm_unavailable"
            )
        await self._scratch(task, "scorer", report)
        return AgentResult(
            agent_type=AgentType.SCORER, report=report, degraded=report.degraded
        )

    # ----------------------------------------------------------------- helper
    async def _scratch(self, task: AgentTask, field: str, value: object) -> None:
        """Best-effort write to the run's Redis scratchpad. A Redis hiccup must
        not fail the analysis, since the scratchpad isn't the source of truth."""
        run_id = str(task.context.get("run_id", workflow.info().workflow_id))
        try:
            await workflow.execute_activity(
                working_memory_write,
                args=[run_id, field, value.model_dump(mode="json")],  # type: ignore[attr-defined]
                start_to_close_timeout=MEMORY_TIMEOUT,
                retry_policy=MEMORY_RETRY,
            )
        except ActivityError:
            workflow.logger.warning("working_memory_write failed; continuing")
