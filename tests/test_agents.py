"""Pure unit tests for the agent brains (prompts/parsers/heuristics) and JSON
parsing. No infrastructure, no mocks — these run anywhere and are the fast inner
loop.
"""

from __future__ import annotations

import math

import pytest

from agents import market_analyst, risk_scorer, sentiment_analyst, supervisor
from agents.parsing import extract_json
from api.models import (
    AgentType,
    MarketAnalysis,
    MarketData,
    PortfolioPosition,
    RiskLevel,
    SentimentAnalysis,
)


# --------------------------------------------------------------- extract_json
def test_extract_json_plain():
    assert extract_json('{"a": 1}') == '{"a": 1}'


def test_extract_json_fenced_with_prose():
    text = 'Here you go:\n```json\n{"a": 1, "b": [2,3]}\n```\nThanks!'
    assert '"a": 1' in extract_json(text)


def test_extract_json_nested_braces():
    text = 'noise {"outer": {"inner": 2}} trailing'
    assert extract_json(text) == '{"outer": {"inner": 2}}'


def test_extract_json_raises_on_garbage():
    with pytest.raises(ValueError):
        extract_json("no json here")
    with pytest.raises(ValueError):
        extract_json("")


# ----------------------------------------------------------- market analyst
def test_realised_volatility_zero_for_flat_series():
    assert market_analyst.realised_volatility([100.0] * 10) == 0.0


def test_realised_volatility_positive_and_annualised():
    prices = [100.0, 102.0, 99.0, 105.0, 101.0]
    vol = market_analyst.realised_volatility(prices)
    assert vol > 0
    # sanity: same series scaled identically gives the same vol (returns invariant)
    vol2 = market_analyst.realised_volatility([p * 2 for p in prices])
    assert math.isclose(vol, vol2, rel_tol=1e-9)


def test_realised_volatility_insufficient_data():
    assert market_analyst.realised_volatility([100.0]) == 0.0
    assert market_analyst.realised_volatility([]) == 0.0


def test_degraded_market_reports_real_numbers():
    data = MarketData(
        ticker="AAPL", current_price=190.0, prices_30d=[180.0, 185.0, 190.0]
    )
    analysis = market_analyst.degraded_market(data)
    assert analysis.current_price == 190.0
    assert analysis.trend == "uptrend"
    assert analysis.volatility_30d >= 0


def test_parse_market_uses_computed_numbers():
    data = MarketData(ticker="AAPL", current_price=190.0, prices_30d=[180.0, 190.0])
    text = '{"trend": "uptrend", "summary": "Strong momentum."}'
    analysis = market_analyst.parse_market(text, data)
    assert analysis.trend == "uptrend"
    assert analysis.summary == "Strong momentum."
    # number comes from our own computation, not the model
    assert analysis.volatility_30d == market_analyst.realised_volatility(
        data.prices_30d
    )


# ------------------------------------------------------------- risk scorer
def test_level_for_thresholds():
    assert risk_scorer.level_for(10) == RiskLevel.LOW
    assert risk_scorer.level_for(40) == RiskLevel.MEDIUM
    assert risk_scorer.level_for(60) == RiskLevel.HIGH
    assert risk_scorer.level_for(90) == RiskLevel.CRITICAL


def test_heuristic_risk_monotonic_in_volatility():
    neutral = SentimentAnalysis(overall_sentiment="neutral", confidence=0.0)
    low = risk_scorer.heuristic_risk(0.1, neutral, False)
    high = risk_scorer.heuristic_risk(0.4, neutral, False)
    assert high > low
    assert 0 <= low <= 100 and 0 <= high <= 100


def test_heuristic_risk_negative_sentiment_raises_score():
    neg = SentimentAnalysis(overall_sentiment="negative", confidence=1.0)
    pos = SentimentAnalysis(overall_sentiment="positive", confidence=1.0)
    assert risk_scorer.heuristic_risk(0.3, neg, False) > risk_scorer.heuristic_risk(
        0.3, pos, False
    )


def test_degraded_report_is_grounded_and_zero_confidence():
    market = MarketAnalysis(trend="downtrend", volatility_30d=0.5, current_price=10.0)
    sentiment = SentimentAnalysis(overall_sentiment="negative", confidence=0.8)
    report = risk_scorer.degraded_report("XYZ", market, sentiment, "llm_unavailable")
    assert report.degraded is True
    assert report.confidence == 0.0
    assert report.reason == "llm_unavailable"
    assert report.risk_score > 0
    assert report.risk_level in RiskLevel


def test_parse_report_clamps_and_enforces_level():
    market = MarketAnalysis(volatility_30d=0.2)
    sentiment = SentimentAnalysis()
    text = (
        '{"risk_score": 250, "risk_level": "bogus", "factors": ["x"], '
        '"recommendation": "hold", "confidence": 2.0}'
    )
    report = risk_scorer.parse_report(text, "AAA", market, sentiment)
    assert report.risk_score == 100.0  # clamped
    assert report.confidence == 1.0  # clamped
    assert report.risk_level == risk_scorer.level_for(100.0)  # derived from score


# ------------------------------------------------------------- supervisor
def test_default_tasks_shape():
    pos = PortfolioPosition(ticker="aapl", size=100, session_id="s1")
    tasks = supervisor.default_tasks(pos)
    assert [t.agent_type for t in tasks] == [
        AgentType.MARKET,
        AgentType.SENTIMENT,
        AgentType.SCORER,
    ]
    assert all(t.ticker == "AAPL" for t in tasks)  # uppercased by validator


def test_parse_tasks_valid():
    pos = PortfolioPosition(ticker="MSFT", size=10, session_id="s1")
    text = '{"market": "m", "sentiment": "s", "scorer": "c"}'
    tasks = supervisor.parse_tasks(text, pos)
    assert len(tasks) == 3
    assert tasks[0].context["focus"] == "m"


def test_parse_tasks_raises_on_missing_key():
    pos = PortfolioPosition(ticker="MSFT", size=10, session_id="s1")
    with pytest.raises((KeyError, ValueError)):
        supervisor.parse_tasks('{"market": "m"}', pos)


# ------------------------------------------------------------- sentiment
def test_parse_sentiment_marks_source():
    text = (
        '{"overall_sentiment": "positive", "confidence": 0.7, '
        '"headline_scores": [{"headline": "h", "sentiment": "positive", "magnitude": 0.9}]}'
    )
    analysis = sentiment_analyst.parse_sentiment(text, ["h"], "real")
    assert analysis.overall_sentiment == "positive"
    assert analysis.headline_scores[0].source == "real"


def test_degraded_sentiment_is_neutral_zero():
    s = sentiment_analyst.degraded_sentiment()
    assert s.overall_sentiment == "neutral"
    assert s.confidence == 0.0
    assert s.headline_scores == []
