"""Workflow tests — RiskWorkflow + AgentWorkflow against a real (local) Temporal
dev server, with every activity mocked.

Covers: the supervisor → parallel market/sentiment children → scorer fan-out and
aggregation, the progress query, idempotent persistence into the result, and the
cancel signal mid-run.
"""

from __future__ import annotations

import asyncio

import pytest
from temporalio import activity
from temporalio.client import WorkflowFailureError
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.testing import WorkflowEnvironment
from temporalio.worker import Worker

from api.models import (
    AgentTask,
    AgentType,
    MarketAnalysis,
    MarketData,
    NewsResult,
    PortfolioPosition,
    RiskLevel,
    RiskReport,
    SentimentAnalysis,
)
from workflows.agent_workflow import AgentWorkflow
from workflows.risk_workflow import RiskWorkflow

TASK_QUEUE = "test-queue"


def make_activities(slow_decompose: bool = False) -> list:
    """Build the mocked activity set (matched to the real ones by name)."""

    @activity.defn(name="decompose_position")
    async def decompose_position(position: PortfolioPosition) -> list[AgentTask]:
        if slow_decompose:
            await asyncio.sleep(0.5)
        return [
            AgentTask(agent_type=AgentType.MARKET, ticker=position.ticker),
            AgentTask(agent_type=AgentType.SENTIMENT, ticker=position.ticker),
            AgentTask(agent_type=AgentType.SCORER, ticker=position.ticker),
        ]

    @activity.defn(name="fetch_market_data")
    async def fetch_market_data(ticker: str) -> MarketData:
        return MarketData(
            ticker=ticker, current_price=190.0, prices_30d=[180.0, 185.0, 190.0]
        )

    @activity.defn(name="summarize_market")
    async def summarize_market(data: MarketData, focus: str) -> MarketAnalysis:
        return MarketAnalysis(
            trend="uptrend", volatility_30d=0.25, current_price=data.current_price
        )

    @activity.defn(name="fetch_news")
    async def fetch_news(ticker: str) -> NewsResult:
        return NewsResult(headlines=["Strong earnings"], source="real")

    @activity.defn(name="simulate_headlines")
    async def simulate_headlines(ticker: str) -> list[str]:
        return []

    @activity.defn(name="score_sentiment")
    async def score_sentiment(
        ticker: str, headlines: list[str], source: str, focus: str
    ) -> SentimentAnalysis:
        return SentimentAnalysis(overall_sentiment="positive", confidence=0.7)

    @activity.defn(name="synthesize_risk")
    async def synthesize_risk(
        ticker: str,
        market: MarketAnalysis,
        sentiment: SentimentAnalysis,
        history: list[RiskReport],
    ) -> RiskReport:
        return RiskReport(
            ticker=ticker,
            risk_score=42.0,
            risk_level=RiskLevel.MEDIUM,
            factors=["volatility", "positive sentiment"],
            recommendation="hold",
            confidence=0.8,
        )

    @activity.defn(name="working_memory_write")
    async def working_memory_write(workflow_id: str, field: str, value: dict) -> None:
        return None

    @activity.defn(name="fetch_recent_reports")
    async def fetch_recent_reports(ticker: str, limit: int) -> list[RiskReport]:
        return []

    @activity.defn(name="persist_report")
    async def persist_report(report: RiskReport, report_id: str) -> RiskReport:
        return report.model_copy(update={"timestamp": "2026-01-01T00:00:00Z"})

    @activity.defn(name="write_dlq")
    async def write_dlq(workflow_id: str, reason: str, state: dict) -> None:
        return None

    @activity.defn(name="record_workflow_start")
    async def record_workflow_start(workflow_id: str) -> None:
        return None

    @activity.defn(name="record_workflow_end")
    async def record_workflow_end(workflow_id: str) -> None:
        return None

    @activity.defn(name="record_analysis")
    async def record_analysis(status: str) -> None:
        return None

    return [
        decompose_position,
        fetch_market_data,
        summarize_market,
        fetch_news,
        simulate_headlines,
        score_sentiment,
        synthesize_risk,
        working_memory_write,
        fetch_recent_reports,
        persist_report,
        write_dlq,
        record_workflow_start,
        record_workflow_end,
        record_analysis,
    ]


async def test_full_analysis_happy_path():
    async with await WorkflowEnvironment.start_local(
        data_converter=pydantic_data_converter
    ) as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[RiskWorkflow, AgentWorkflow],
            activities=make_activities(),
        ):
            pos = PortfolioPosition(ticker="AAPL", size=100, session_id="s1")
            handle = await env.client.start_workflow(
                RiskWorkflow.run, pos, id="wf-happy", task_queue=TASK_QUEUE
            )
            result = await handle.result()

            assert result.risk_score == 42.0
            assert result.risk_level == RiskLevel.MEDIUM
            assert result.session_id == "s1"  # stamped by the workflow
            assert result.timestamp is not None  # stamped by persist activity

            progress = await handle.query(RiskWorkflow.progress)
            assert progress.supervisor.value == "done"
            assert progress.market.value == "done"
            assert progress.sentiment.value == "done"
            assert progress.scorer.value == "done"


async def test_cancel_signal_aborts_run():
    async with await WorkflowEnvironment.start_local(
        data_converter=pydantic_data_converter
    ) as env:
        async with Worker(
            env.client,
            task_queue=TASK_QUEUE,
            workflows=[RiskWorkflow, AgentWorkflow],
            activities=make_activities(slow_decompose=True),
        ):
            pos = PortfolioPosition(ticker="AAPL", size=100, session_id="s1")
            handle = await env.client.start_workflow(
                RiskWorkflow.run, pos, id="wf-cancel", task_queue=TASK_QUEUE
            )
            await asyncio.sleep(0.2)  # let it enter the slow supervisor step
            await handle.signal(RiskWorkflow.cancel)
            with pytest.raises(WorkflowFailureError):
                await handle.result()
