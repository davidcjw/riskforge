"""Risk scorer agent — synthesises market + sentiment into the final RiskReport.

Claude Sonnet (reasoning tier) produces the score, factors and recommendation,
optionally informed by the last few reports for this ticker (episodic memory).
A pure heuristic (`heuristic_risk`) provides both a sanity anchor and the
degraded-mode fallback, so even with no LLM the system returns a defensible,
numerically-grounded score rather than crashing.
"""

from __future__ import annotations

import json

from agents.parsing import extract_json
from api.models import MarketAnalysis, RiskLevel, RiskReport, SentimentAnalysis

SYSTEM = (
    "You are a portfolio risk scorer. Combine market and sentiment analysis into "
    "a single 0-100 risk score with a level, contributing factors, and a short "
    "recommendation. Respond ONLY with JSON."
)


def level_for(score: float) -> RiskLevel:
    if score < 25:
        return RiskLevel.LOW
    if score < 50:
        return RiskLevel.MEDIUM
    if score < 75:
        return RiskLevel.HIGH
    return RiskLevel.CRITICAL


def heuristic_risk(
    volatility_30d: float,
    sentiment: SentimentAnalysis,
    data_gap: bool,
) -> float:
    """Deterministic 0-100 risk estimate from volatility + sentiment.

    Volatility dominates; sentiment nudges the score up (negative) or down
    (positive) in proportion to its confidence; missing data adds uncertainty.
    """
    score = min(80.0, volatility_30d * 150.0)
    if sentiment.overall_sentiment == "negative":
        score += sentiment.confidence * 15.0
    elif sentiment.overall_sentiment == "positive":
        score -= sentiment.confidence * 10.0
    if data_gap:
        score += 5.0
    return max(0.0, min(100.0, round(score, 1)))


def build_messages(
    ticker: str,
    market: MarketAnalysis,
    sentiment: SentimentAnalysis,
    history: list[RiskReport],
) -> tuple[str, str]:
    hist_lines = (
        "\n".join(
            f"- {r.timestamp or '?'}: score {r.risk_score} ({r.risk_level.value})"
            for r in history
        )
        or "- none"
    )
    anchor = heuristic_risk(market.volatility_30d, sentiment, market.data_gap)
    user = (
        f"ticker: {ticker}\n"
        f"market: trend={market.trend}, volatility_30d={market.volatility_30d:.4f}, "
        f"price={market.current_price}, note=\"{market.summary}\", "
        f"data_gap={market.data_gap}\n"
        f"sentiment: {sentiment.overall_sentiment} "
        f"(confidence {sentiment.confidence:.2f})\n"
        f"prior_reports_for_ticker:\n{hist_lines}\n"
        f"heuristic_anchor_score: {anchor}\n\n"
        "Respond with JSON of exactly this shape:\n"
        "{\n"
        '  "risk_score": <0-100>,\n'
        '  "risk_level": "low|medium|high|critical",\n'
        '  "factors": ["<factor>", "..."],\n'
        '  "recommendation": "<one or two sentences>",\n'
        '  "confidence": <0.0-1.0>\n'
        "}"
    )
    return SYSTEM, user


def parse_report(
    text: str,
    ticker: str,
    market: MarketAnalysis,
    sentiment: SentimentAnalysis,
) -> RiskReport:
    """Validate the model's synthesis into a RiskReport (clamped, level enforced)."""
    data = json.loads(extract_json(text))
    score = max(0.0, min(100.0, float(data["risk_score"])))
    try:
        level = RiskLevel(str(data.get("risk_level", "")).lower())
    except ValueError:
        level = level_for(score)
    factors = [str(f) for f in data.get("factors", [])]
    return RiskReport(
        ticker=ticker,
        risk_score=score,
        risk_level=level,
        factors=factors,
        recommendation=str(data.get("recommendation", "")),
        confidence=max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
        data_gap=market.data_gap,
    )


def degraded_report(
    ticker: str,
    market: MarketAnalysis,
    sentiment: SentimentAnalysis,
    reason: str,
) -> RiskReport:
    """Heuristic-only report used when the LLM is unavailable (confidence=0)."""
    score = heuristic_risk(market.volatility_30d, sentiment, market.data_gap)
    factors = [
        f"Annualised 30d volatility {market.volatility_30d:.2f}",
        f"Trend: {market.trend}",
        f"News sentiment: {sentiment.overall_sentiment}",
    ]
    if market.data_gap:
        factors.append("Market data gap — score carries extra uncertainty")
    return RiskReport(
        ticker=ticker,
        risk_score=score,
        risk_level=level_for(score),
        factors=factors,
        recommendation=(
            "Heuristic estimate only (LLM unavailable). Treat as indicative; "
            "re-run when the model service is restored."
        ),
        confidence=0.0,
        degraded=True,
        reason=reason,
        data_gap=market.data_gap,
    )
