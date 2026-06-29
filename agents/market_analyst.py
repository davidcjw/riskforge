"""Market analyst agent — turns raw price history into a MarketAnalysis.

Realised volatility is computed in *pure Python* (deterministic, testable, and
available even with no LLM); Claude Haiku is used only to write the qualitative
trend/summary on top of those numbers. That split is what lets the market step
degrade gracefully: if the model is unavailable we still return real numbers.
"""

from __future__ import annotations

import json
import math

from agents.parsing import extract_json
from api.models import MarketAnalysis, MarketData

SYSTEM = (
    "You are a market analyst. Given recent price statistics, describe the trend "
    "and price action concisely. Respond ONLY with JSON."
)


def realised_volatility(prices: list[float]) -> float:
    """Annualised realised volatility from a series of daily closes.

    Standard deviation of daily log returns, scaled by sqrt(252). Returns 0.0
    when there is insufficient data. Pure + deterministic.
    """
    if len(prices) < 2:
        return 0.0
    returns = []
    for prev, cur in zip(prices, prices[1:], strict=False):
        if prev > 0 and cur > 0:
            returns.append(math.log(cur / prev))
    if len(returns) < 2:
        return 0.0
    mean = sum(returns) / len(returns)
    var = sum((r - mean) ** 2 for r in returns) / (len(returns) - 1)
    return math.sqrt(var) * math.sqrt(252)


def _trend_hint(prices: list[float]) -> str:
    if len(prices) < 2 or prices[0] <= 0:
        return "unknown"
    change = (prices[-1] - prices[0]) / prices[0]
    if change > 0.03:
        return "uptrend"
    if change < -0.03:
        return "downtrend"
    return "sideways"


def build_messages(data: MarketData, focus: str) -> tuple[str, str]:
    vol = realised_volatility(data.prices_30d)
    hint = _trend_hint(data.prices_30d)
    user = (
        f"Focus: {focus}\n"
        f"ticker: {data.ticker}\n"
        f"current_price: {data.current_price}\n"
        f"30d_realised_volatility (annualised): {vol:.4f}\n"
        f"30d_price_change_hint: {hint}\n"
        f"avg_daily_volume: {data.avg_volume}\n\n"
        "Respond with JSON of exactly this shape:\n"
        "{\n"
        '  "trend": "uptrend|downtrend|sideways",\n'
        '  "summary": "<two-sentence read on price action, support/resistance>"\n'
        "}"
    )
    return SYSTEM, user


def parse_market(text: str, data: MarketData) -> MarketAnalysis:
    """Validate the model's market read; numbers come from our own computation."""
    parsed = json.loads(extract_json(text))
    return MarketAnalysis(
        trend=str(parsed.get("trend", _trend_hint(data.prices_30d))),
        volatility_30d=realised_volatility(data.prices_30d),
        current_price=data.current_price,
        summary=str(parsed.get("summary", "")),
        data_gap=data.data_gap,
    )


def degraded_market(data: MarketData) -> MarketAnalysis:
    """Numbers-only analysis used when the LLM is unavailable or data is missing."""
    return MarketAnalysis(
        trend=_trend_hint(data.prices_30d),
        volatility_30d=realised_volatility(data.prices_30d),
        current_price=data.current_price,
        summary=(
            "Market data unavailable; proceeding without price commentary."
            if data.data_gap
            else "LLM unavailable; numeric volatility/trend reported without commentary."
        ),
        data_gap=data.data_gap,
    )
