"""Sentiment analyst agent — scores news headlines for a ticker.

Headlines come from the market data activity (real headlines from yfinance when
available; LLM-simulated and clearly labelled when not). Claude Haiku tags each
headline positive/negative/neutral with a magnitude, and we derive an overall
sentiment. The headline *source* is tracked so a downstream reader can tell real
signal from simulated.
"""

from __future__ import annotations

import json

from agents.parsing import extract_json
from api.models import HeadlineScore, SentimentAnalysis

SYSTEM = (
    "You are a financial news sentiment analyst. Score each headline's sentiment "
    "toward the company and how strong that signal is. Respond ONLY with JSON."
)


def build_messages(ticker: str, headlines: list[str], focus: str) -> tuple[str, str]:
    joined = "\n".join(f"- {h}" for h in headlines)
    user = (
        f"Focus: {focus}\n"
        f"ticker: {ticker}\n"
        f"headlines:\n{joined}\n\n"
        "Respond with JSON of exactly this shape:\n"
        "{\n"
        '  "overall_sentiment": "positive|negative|neutral",\n'
        '  "confidence": <0.0-1.0>,\n'
        '  "headline_scores": [\n'
        '    {"headline": "<text>", "sentiment": "positive|negative|neutral", '
        '"magnitude": <0.0-1.0>}\n'
        "  ]\n"
        "}"
    )
    return SYSTEM, user


def build_simulate_messages(ticker: str) -> tuple[str, str]:
    """Prompt to generate plausible (clearly simulated) headlines when no real
    news feed is available. Labelled as simulated downstream so the synthetic
    signal is never mistaken for real reporting."""
    system = (
        "You generate realistic but SIMULATED financial news headlines for "
        "testing. Respond ONLY with JSON."
    )
    user = (
        f"Generate 3 realistic, varied news headlines for ticker {ticker}.\n"
        'Respond with JSON: {"headlines": ["...", "...", "..."]}'
    )
    return system, user


def parse_simulated_headlines(text: str) -> list[str]:
    data = json.loads(extract_json(text))
    return [str(h) for h in data.get("headlines", [])][:3]


def parse_sentiment(
    text: str, headlines: list[str], source: str
) -> SentimentAnalysis:
    """Validate the model's sentiment scoring."""
    data = json.loads(extract_json(text))
    scores: list[HeadlineScore] = []
    for s in data.get("headline_scores", []):
        scores.append(
            HeadlineScore(
                headline=str(s.get("headline", "")),
                sentiment=s.get("sentiment", "neutral"),
                magnitude=float(s.get("magnitude", 0.0)),
                source="real" if source == "real" else "simulated",
            )
        )
    return SentimentAnalysis(
        overall_sentiment=data.get("overall_sentiment", "neutral"),
        confidence=float(data.get("confidence", 0.0)),
        headline_scores=scores,
    )


def degraded_sentiment() -> SentimentAnalysis:
    """Neutral, zero-confidence sentiment used when the LLM is unavailable."""
    return SentimentAnalysis(
        overall_sentiment="neutral", confidence=0.0, headline_scores=[]
    )
