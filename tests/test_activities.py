"""Activity tests — each activity in isolation via Temporal's ActivityEnvironment.

The Anthropic SDK is never called: ``complete_json`` is patched to return canned
text (or raise), so we exercise the activity's validation/degradation logic and
the circuit breaker deterministically.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

import pytest
from prometheus_client import REGISTRY
from temporalio.exceptions import ApplicationError
from temporalio.testing import ActivityEnvironment

from activities import llm_activities, llm_client
from activities.llm_client import (
    _FAILURE_THRESHOLD,
    ClaudeCliError,
    LlmUsage,
    _Breaker,
    complete_json,
    cost_usd,
    extract_cli_text,
    usage_from_cli,
)
from api.models import MarketData, PortfolioPosition


@dataclass
class FakeSettings:
    llm_enabled: bool


@pytest.fixture
def env() -> ActivityEnvironment:
    return ActivityEnvironment()


# -------------------------------------------------------------- degraded path
async def test_summarize_market_degraded_without_key(env, monkeypatch):
    monkeypatch.setattr(llm_activities, "get_settings", lambda: FakeSettings(False))
    data = MarketData(ticker="AAPL", current_price=190.0, prices_30d=[180.0, 190.0])
    result = await env.run(llm_activities.summarize_market, data, "focus")
    assert "unavailable" in result.summary.lower()
    assert result.current_price == 190.0


async def test_decompose_degraded_without_key(env, monkeypatch):
    monkeypatch.setattr(llm_activities, "get_settings", lambda: FakeSettings(False))
    pos = PortfolioPosition(ticker="AAPL", size=100, session_id="s1")
    tasks = await env.run(llm_activities.decompose_position, pos)
    assert len(tasks) == 3


# -------------------------------------------------------------- success path
async def test_summarize_market_success(env, monkeypatch):
    monkeypatch.setattr(llm_activities, "get_settings", lambda: FakeSettings(True))

    async def fake_complete(**_):
        return '{"trend": "uptrend", "summary": "Momentum building."}'

    monkeypatch.setattr(llm_activities, "complete_json", fake_complete)
    data = MarketData(ticker="AAPL", current_price=190.0, prices_30d=[180.0, 190.0])
    result = await env.run(llm_activities.summarize_market, data, "focus")
    assert result.trend == "uptrend"
    assert result.summary == "Momentum building."


# -------------------------------------------------------------- parse failure
async def test_summarize_market_parse_failure_raises(env, monkeypatch):
    monkeypatch.setattr(llm_activities, "get_settings", lambda: FakeSettings(True))

    async def bad_complete(**_):
        return "this is not json at all"

    monkeypatch.setattr(llm_activities, "complete_json", bad_complete)
    data = MarketData(ticker="AAPL", current_price=190.0, prices_30d=[180.0, 190.0])
    with pytest.raises(ApplicationError):
        await env.run(llm_activities.summarize_market, data, "focus")


# -------------------------------------------------------------- circuit breaker
def test_circuit_breaker_trips_after_threshold():
    b = _Breaker()
    assert b.allow() is True
    for _ in range(_FAILURE_THRESHOLD):
        b.record_failure()
    assert b.allow() is False  # open during cooldown


def test_circuit_breaker_half_opens_after_cooldown(monkeypatch):
    clock = {"t": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])
    b = _Breaker()
    for _ in range(_FAILURE_THRESHOLD):
        b.record_failure()
    assert b.allow() is False
    clock["t"] += 61.0  # past the 60s cooldown
    assert b.allow() is True  # half-open trial permitted
    b.record_success()
    assert b.allow() is True  # closed again


def test_circuit_breaker_resets_on_success():
    b = _Breaker()
    for _ in range(_FAILURE_THRESHOLD - 1):
        b.record_failure()
    b.record_success()
    assert b.consecutive_failures == 0
    assert b.opened_at is None


# -------------------------------------------------------------- claude -p CLI
def test_extract_cli_text_success_unwraps_fenced_result():
    out = json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "result": '```json\n{"trend":"uptrend"}\n```',
        }
    )
    assert '"trend":"uptrend"' in extract_cli_text(out)


def test_extract_cli_text_error_result_raises():
    out = json.dumps({"subtype": "error_during_execution", "is_error": True, "result": ""})
    with pytest.raises(ClaudeCliError):
        extract_cli_text(out)


def test_extract_cli_text_non_json_raises():
    with pytest.raises(ClaudeCliError):
        extract_cli_text("not json at all")


def test_usage_from_cli_reads_token_fields():
    data = {
        "usage": {
            "input_tokens": 12,
            "output_tokens": 34,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 200,
        }
    }
    u = usage_from_cli(data)
    assert (u.input_tokens, u.output_tokens, u.cache_read, u.cache_creation) == (
        12,
        34,
        100,
        200,
    )


def test_cost_usd_excludes_cache_and_uses_pricing():
    # Sonnet 4.6: $3/1M in, $15/1M out. Cache tokens must not affect cost.
    u = LlmUsage(input_tokens=1_000_000, output_tokens=1_000_000, cache_read=9_999)
    assert cost_usd("claude-sonnet-4-6", u) == pytest.approx(18.0)
    assert cost_usd("unknown-model", u) == 0.0


async def test_complete_json_routes_to_cli_and_records_usage(monkeypatch):
    llm_client._breaker.record_success()  # ensure the shared breaker is closed

    class S:
        llm_provider = "claude_cli"
        claude_cli_path = "claude"

    monkeypatch.setattr(llm_client, "get_settings", lambda: S())

    async def fake_cli(model, system, user):
        return '{"ok": true}', LlmUsage(input_tokens=10, output_tokens=20)

    monkeypatch.setattr(llm_client, "_complete_cli", fake_cli)

    before = (
        REGISTRY.get_sample_value(
            "riskforge_llm_tokens_total",
            {"model": "claude-haiku-4-5-20251001", "agent": "ttest", "type": "input"},
        )
        or 0.0
    )
    out = await complete_json(
        model="claude-haiku-4-5-20251001", system="s", user="u", agent="ttest"
    )
    after = REGISTRY.get_sample_value(
        "riskforge_llm_tokens_total",
        {"model": "claude-haiku-4-5-20251001", "agent": "ttest", "type": "input"},
    )
    assert out == '{"ok": true}'
    assert after - before == 10.0
