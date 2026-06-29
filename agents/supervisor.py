"""Supervisor agent — decomposes a portfolio position into specialist sub-tasks.

Uses Claude Sonnet (reasoning tier) to decide what each specialist should focus
on, but the *structure* of the decomposition is fixed (market + sentiment +
scorer), so a deterministic fallback can stand in when the LLM is unavailable.

Pure module: prompt construction + response parsing only. The Temporal activity
in ``activities/llm_activities.py`` owns the actual API call and retries.
"""

from __future__ import annotations

from agents.parsing import extract_json
from api.models import AgentTask, AgentType, PortfolioPosition

SYSTEM = (
    "You are the supervisor of a portfolio-risk analysis crew. You break a "
    "position into focused instructions for three specialists: a market analyst "
    "(price action & volatility), a sentiment analyst (news sentiment), and a "
    "risk scorer (final synthesis). Respond ONLY with JSON."
)


def build_messages(position: PortfolioPosition) -> tuple[str, str]:
    """Return ``(system, user)`` prompt for task decomposition."""
    user = (
        "Decompose the analysis of this position into focused instructions.\n"
        f"ticker: {position.ticker}\n"
        f"size: {position.size} {position.currency}\n\n"
        "Respond with JSON of exactly this shape:\n"
        "{\n"
        '  "market": "<one-sentence instruction for the market analyst>",\n'
        '  "sentiment": "<one-sentence instruction for the sentiment analyst>",\n'
        '  "scorer": "<one-sentence instruction for the risk scorer>"\n'
        "}"
    )
    return SYSTEM, user


def _task(agent_type: AgentType, position: PortfolioPosition, focus: str) -> AgentTask:
    return AgentTask(
        agent_type=agent_type,
        ticker=position.ticker,
        context={
            "size": position.size,
            "currency": position.currency,
            "focus": focus,
        },
    )


def parse_tasks(text: str, position: PortfolioPosition) -> list[AgentTask]:
    """Validate the model's decomposition into three AgentTasks.

    Raises ``ValueError`` on malformed output so the activity can retry.
    """
    import json

    data = json.loads(extract_json(text))
    market = str(data["market"])
    sentiment = str(data["sentiment"])
    scorer = str(data["scorer"])
    return [
        _task(AgentType.MARKET, position, market),
        _task(AgentType.SENTIMENT, position, sentiment),
        _task(AgentType.SCORER, position, scorer),
    ]


def default_tasks(position: PortfolioPosition) -> list[AgentTask]:
    """Deterministic fallback decomposition (used when the LLM is unavailable).

    The crew is fixed, so we can always produce a sensible plan without a model
    call — this is what keeps the supervisor step degradable rather than fatal.
    """
    return [
        _task(
            AgentType.MARKET,
            position,
            "Summarise 30-day trend, realised volatility, and price level.",
        ),
        _task(
            AgentType.SENTIMENT,
            position,
            "Assess recent news sentiment and its strength.",
        ),
        _task(
            AgentType.SCORER,
            position,
            "Combine market and sentiment into a 0-100 risk score.",
        ),
    ]
