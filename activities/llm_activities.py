"""LLM activities — every Anthropic call in the system lives here.

Each activity:
  * short-circuits to the deterministic degraded result when no API key is
    configured (graceful degradation, not failure);
  * otherwise calls the model and validates the response with Pydantic, raising
    ``ApplicationError`` on a parse failure so Temporal retries the activity;
  * heartbeats so the server knows it's alive on slow calls.

The *workflow* decides what to do once an activity's retries are exhausted
(substitute a degraded result) — activities just do the work or fail.
"""

from __future__ import annotations

import anthropic
from temporalio import activity
from temporalio.exceptions import ApplicationError

from activities.common import bind_log_context
from activities.llm_client import CircuitBreakerOpen, complete_json
from agents import market_analyst, risk_scorer, sentiment_analyst, supervisor
from api.models import (
    AgentTask,
    MarketAnalysis,
    MarketData,
    PortfolioPosition,
    RiskReport,
    SentimentAnalysis,
)
from config import MODEL_FAST, MODEL_REASONING, get_settings
from observability.logging import get_logger

log = get_logger("riskforge.llm_activity")


@activity.defn
async def decompose_position(position: PortfolioPosition) -> list[AgentTask]:
    """Supervisor: break the position into three specialist tasks (Sonnet)."""
    bind_log_context(position.ticker)
    activity.heartbeat("decompose")
    settings = get_settings()
    if not settings.llm_enabled:
        log.info("supervisor_degraded", reason="llm_unavailable")
        return supervisor.default_tasks(position)

    system, user = supervisor.build_messages(position)
    text = await complete_json(
        model=MODEL_REASONING, system=system, user=user, agent="supervisor"
    )
    try:
        return supervisor.parse_tasks(text, position)
    except (ValueError, KeyError) as exc:
        raise ApplicationError(
            "supervisor parse failure", str(exc), type="ParseError"
        ) from exc


@activity.defn
async def summarize_market(data: MarketData, focus: str) -> MarketAnalysis:
    """Market analyst: qualitative read on top of computed numbers (Haiku)."""
    bind_log_context(data.ticker)
    activity.heartbeat("summarize_market")
    settings = get_settings()
    if not settings.llm_enabled or data.data_gap:
        return market_analyst.degraded_market(data)

    system, user = market_analyst.build_messages(data, focus)
    text = await complete_json(
        model=MODEL_FAST, system=system, user=user, agent="market"
    )
    try:
        return market_analyst.parse_market(text, data)
    except (ValueError, KeyError) as exc:
        raise ApplicationError(
            "market parse failure", str(exc), type="ParseError"
        ) from exc


@activity.defn
async def simulate_headlines(ticker: str) -> list[str]:
    """Generate clearly-simulated headlines when no real news feed is available."""
    bind_log_context(ticker)
    activity.heartbeat("simulate_headlines")
    if not get_settings().llm_enabled:
        return []
    system, user = sentiment_analyst.build_simulate_messages(ticker)
    text = await complete_json(
        model=MODEL_FAST, system=system, user=user, agent="sentiment_sim"
    )
    try:
        return sentiment_analyst.parse_simulated_headlines(text)
    except (ValueError, KeyError) as exc:
        raise ApplicationError(
            "headline simulation parse failure", str(exc), type="ParseError"
        ) from exc


@activity.defn
async def score_sentiment(
    ticker: str, headlines: list[str], source: str, focus: str
) -> SentimentAnalysis:
    """Sentiment analyst: tag each headline and derive overall sentiment (Haiku)."""
    bind_log_context(ticker)
    activity.heartbeat("score_sentiment")
    settings = get_settings()
    if not settings.llm_enabled or not headlines:
        return sentiment_analyst.degraded_sentiment()

    system, user = sentiment_analyst.build_messages(ticker, headlines, focus)
    text = await complete_json(
        model=MODEL_FAST, system=system, user=user, agent="sentiment"
    )
    try:
        return sentiment_analyst.parse_sentiment(text, headlines, source)
    except (ValueError, KeyError) as exc:
        raise ApplicationError(
            "sentiment parse failure", str(exc), type="ParseError"
        ) from exc


@activity.defn
async def synthesize_risk(
    ticker: str,
    market: MarketAnalysis,
    sentiment: SentimentAnalysis,
    history: list[RiskReport],
) -> RiskReport:
    """Risk scorer: synthesise the final RiskReport (Sonnet)."""
    bind_log_context(ticker)
    activity.heartbeat("synthesize_risk")
    settings = get_settings()
    if not settings.llm_enabled:
        return risk_scorer.degraded_report(ticker, market, sentiment, "llm_unavailable")

    system, user = risk_scorer.build_messages(ticker, market, sentiment, history)
    text = await complete_json(
        model=MODEL_REASONING, system=system, user=user, agent="scorer"
    )
    try:
        return risk_scorer.parse_report(text, ticker, market, sentiment)
    except (ValueError, KeyError) as exc:
        raise ApplicationError(
            "risk synthesis parse failure", str(exc), type="ParseError"
        ) from exc


# Exceptions the workflow treats as "LLM unavailable → degrade" once retries are
# exhausted. Imported by the workflow's fallback handling.
LLM_FAILURES = (anthropic.APIError, CircuitBreakerOpen)
