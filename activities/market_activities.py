"""Market data activities — fetch price history and news via yfinance.

yfinance is an unofficial, sometimes-flaky source, so these activities are the
front line of the graceful-degradation story: on any fetch failure they return a
``data_gap`` sentinel (or empty news) rather than raising, letting the workflow
proceed with whatever signal it has. yfinance is synchronous, so calls run in a
thread to avoid blocking the worker's event loop, with a heartbeat first.
"""

from __future__ import annotations

from temporalio import activity

from activities.common import bind_log_context
from api.models import MarketData, NewsResult
from observability.logging import get_logger

log = get_logger("riskforge.market_activity")


def _fetch_market_sync(ticker: str) -> MarketData:
    import yfinance as yf

    t = yf.Ticker(ticker)
    hist = t.history(period="1mo")
    if hist is None or hist.empty:
        return MarketData(ticker=ticker, data_gap=True, error="no price history")
    closes = [float(c) for c in hist["Close"].tolist() if c == c]  # drop NaN
    volumes = [float(v) for v in hist["Volume"].tolist() if v == v]
    if not closes:
        return MarketData(ticker=ticker, data_gap=True, error="empty close series")
    return MarketData(
        ticker=ticker,
        current_price=closes[-1],
        prices_30d=closes,
        avg_volume=(sum(volumes) / len(volumes)) if volumes else 0.0,
        data_gap=False,
    )


@activity.defn
async def fetch_market_data(ticker: str) -> MarketData:
    """Fetch ~30d of daily closes + average volume. Degrades to ``data_gap`` on
    any failure rather than raising — the analysis can still proceed."""
    import asyncio

    bind_log_context(ticker)
    activity.heartbeat("fetch_market_data")
    try:
        data = await asyncio.to_thread(_fetch_market_sync, ticker)
    except Exception as exc:  # noqa: BLE001 — degrade, don't crash the workflow
        log.warning("market_fetch_failed", error=str(exc))
        return MarketData(ticker=ticker, data_gap=True, error=str(exc))
    if data.data_gap:
        log.warning("market_data_gap", reason=data.error)
    return data


def _fetch_news_sync(ticker: str) -> NewsResult:
    import yfinance as yf

    items = getattr(yf.Ticker(ticker), "news", None) or []
    headlines: list[str] = []
    for item in items:
        # yfinance has changed this shape over versions; handle both.
        title = item.get("title") if isinstance(item, dict) else None
        if not title and isinstance(item, dict):
            content = item.get("content")
            if isinstance(content, dict):
                title = content.get("title")
        if title:
            headlines.append(str(title))
    headlines = headlines[:5]
    return NewsResult(
        headlines=headlines, source="real" if headlines else "none"
    )


@activity.defn
async def fetch_news(ticker: str) -> NewsResult:
    """Fetch real news headlines; returns ``source="none"`` if unavailable (the
    sentiment child then falls back to LLM-simulated headlines)."""
    import asyncio

    bind_log_context(ticker)
    activity.heartbeat("fetch_news")
    try:
        return await asyncio.to_thread(_fetch_news_sync, ticker)
    except Exception as exc:  # noqa: BLE001 — degrade to no-news
        log.warning("news_fetch_failed", error=str(exc))
        return NewsResult(headlines=[], source="none")
