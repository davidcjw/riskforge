"""Pydantic v2 models — the single source of truth for every datatype that
crosses a process, Workflow, Activity, or API boundary in RiskForge.

Why one module: Temporal serialises Workflow/Activity arguments and return
values with the Pydantic data converter (see ``worker/main.py``), so these
models *are* the wire format. The API request/response shapes live here too so
that there is exactly one place a reviewer has to read to understand the data.

This module is pure Pydantic — no FastAPI, no I/O, no settings — which is what
makes it safe to import from Workflow code running inside the Temporal sandbox.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Sentiment = Literal["positive", "negative", "neutral"]


class AgentType(StrEnum):
    """The specialist roles the supervisor fans work out to."""

    MARKET = "market"
    SENTIMENT = "sentiment"
    SCORER = "scorer"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Stage(StrEnum):
    """Lifecycle of a single sub-task, surfaced through the progress query."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


# --------------------------------------------------------------------------- #
# Inputs                                                                       #
# --------------------------------------------------------------------------- #
class PortfolioPosition(BaseModel):
    """A single position a user wants risk-assessed. The Workflow input."""

    ticker: str
    size: float = Field(gt=0, description="Position size in the given currency")
    currency: str = "USD"
    session_id: str = Field(description="Caller-supplied id; groups reports over time")

    @field_validator("ticker")
    @classmethod
    def _upper(cls, v: str) -> str:
        v = v.strip().upper()
        if not v:
            raise ValueError("ticker must be non-empty")
        return v

    @field_validator("currency")
    @classmethod
    def _upper_ccy(cls, v: str) -> str:
        return v.strip().upper()


class AgentTask(BaseModel):
    """A unit of work the supervisor hands to one specialist child workflow."""

    agent_type: AgentType
    ticker: str
    # Free-form payload: the scorer task carries the upstream market + sentiment
    # analyses here, plus any episodic history. Kept as a dict so the supervisor
    # decomposition stays uniform across agent types.
    context: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Intermediate analyses                                                        #
# --------------------------------------------------------------------------- #
class MarketData(BaseModel):
    """Raw market data fetched from yfinance, before LLM summarisation."""

    ticker: str
    current_price: float = 0.0
    prices_30d: list[float] = Field(default_factory=list)
    avg_volume: float = 0.0
    data_gap: bool = False
    error: str | None = None


class NewsResult(BaseModel):
    """Headlines fetched for sentiment analysis, with provenance."""

    headlines: list[str] = Field(default_factory=list)
    source: Literal["real", "none"] = "none"


class MarketAnalysis(BaseModel):
    trend: str = "unknown"
    volatility_30d: float = 0.0
    current_price: float = 0.0
    summary: str = ""
    data_gap: bool = False


class HeadlineScore(BaseModel):
    headline: str
    sentiment: Sentiment = "neutral"
    magnitude: float = Field(default=0.0, ge=0.0, le=1.0)
    source: Literal["real", "simulated"] = "simulated"


class SentimentAnalysis(BaseModel):
    overall_sentiment: Sentiment = "neutral"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    headline_scores: list[HeadlineScore] = Field(default_factory=list)


class RiskReport(BaseModel):
    """The final deliverable. Persisted to episodic memory (DynamoDB)."""

    ticker: str
    risk_score: float = Field(ge=0.0, le=100.0)
    risk_level: RiskLevel
    factors: list[str] = Field(default_factory=list)
    recommendation: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    # Provenance / health flags — set when the system degraded rather than crashed.
    degraded: bool = False
    reason: str | None = None
    data_gap: bool = False
    # Stamped at persistence time (ISO-8601); never inside Workflow code.
    session_id: str | None = None
    timestamp: str | None = None


class AgentResult(BaseModel):
    """What a specialist child workflow returns to the parent.

    Only the field matching ``agent_type`` is populated; the union-by-optional
    shape keeps the child workflow contract uniform while staying typed.
    """

    agent_type: AgentType
    ok: bool = True
    market: MarketAnalysis | None = None
    sentiment: SentimentAnalysis | None = None
    report: RiskReport | None = None
    degraded: bool = False
    reason: str | None = None


# --------------------------------------------------------------------------- #
# Progress (exposed via @workflow.query)                                       #
# --------------------------------------------------------------------------- #
class Progress(BaseModel):
    """Live snapshot of a run, returned by the Workflow's progress query
    without interrupting execution."""

    supervisor: Stage = Stage.PENDING
    market: Stage = Stage.PENDING
    sentiment: Stage = Stage.PENDING
    scorer: Stage = Stage.PENDING
    cancelled: bool = False


# --------------------------------------------------------------------------- #
# API request / response                                                       #
# --------------------------------------------------------------------------- #
class AnalysisRequest(BaseModel):
    ticker: str
    size: float = Field(gt=0)
    currency: str = "USD"
    session_id: str | None = None


class AnalysisStartResponse(BaseModel):
    workflow_id: str
    status: Literal["started"] = "started"


class AnalysisStatusResponse(BaseModel):
    workflow_id: str
    status: Literal["running", "completed", "failed"]
    progress: Progress
    result: RiskReport | None = None


class CancelResponse(BaseModel):
    workflow_id: str
    status: Literal["cancel_requested"] = "cancel_requested"


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready", "degraded"]
    checks: dict[str, bool]
