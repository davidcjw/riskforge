"""Anthropic client + circuit breaker — the only place that talks to the LLM.

This is activity-side (impure) code: it makes network calls, records metrics,
and holds worker-local breaker state. Workflow code never imports it, preserving
determinism.

Circuit breaker (worker-local, best-effort): after 5 consecutive failures the
breaker opens, logs a critical alert, and **fast-fails** subsequent calls for a
60s cooldown so Temporal's activity retries don't hammer a provider that's
already down. After the cooldown one trial call is allowed (half-open); success
closes the breaker, failure re-opens it. State is per worker process — honest
about not being distributed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from time import perf_counter

import anthropic

from config import get_settings
from observability.logging import get_logger
from observability.metrics import llm_call_duration_seconds, llm_errors_total

log = get_logger("riskforge.llm")

_FAILURE_THRESHOLD = 5
_COOLDOWN_SECONDS = 60.0


class CircuitBreakerOpen(Exception):
    """Raised when the breaker is open; treated as a retryable failure."""


@dataclass
class _Breaker:
    consecutive_failures: int = 0
    opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        if time.monotonic() - self.opened_at >= _COOLDOWN_SECONDS:
            return True  # half-open: permit a single trial
        return False

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.consecutive_failures += 1
        if self.consecutive_failures >= _FAILURE_THRESHOLD and self.opened_at is None:
            self.opened_at = time.monotonic()
            log.critical(
                "llm_circuit_open",
                consecutive_failures=self.consecutive_failures,
                cooldown_seconds=_COOLDOWN_SECONDS,
            )
        elif self.opened_at is not None:
            # Failure during the half-open trial — restart the cooldown.
            self.opened_at = time.monotonic()


_breaker = _Breaker()
_client: anthropic.AsyncAnthropic | None = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        settings = get_settings()
        # Keep SDK retries low; Temporal's activity retry policy is the primary
        # retry mechanism, and the breaker guards the provider.
        _client = anthropic.AsyncAnthropic(
            api_key=settings.anthropic_api_key, max_retries=1
        )
    return _client


def _classify(exc: Exception) -> str:
    """Coarse error_type label for the llm_errors_total metric."""
    if isinstance(exc, anthropic.RateLimitError):
        return "rate_limit"
    if isinstance(exc, anthropic.AuthenticationError):
        return "auth"
    if isinstance(exc, anthropic.BadRequestError):
        return "bad_request"
    if isinstance(exc, anthropic.APIConnectionError):
        return "connection"
    if isinstance(exc, anthropic.APIStatusError):
        return "api_status"
    return "unknown"


async def complete_json(
    *, model: str, system: str, user: str, agent: str
) -> str:
    """Make one Anthropic call and return the concatenated text content.

    Records latency + errors, drives the circuit breaker, and tolerates thinking
    blocks (only text blocks are returned). Raises on failure so the calling
    activity can convert it to a Temporal retry / degraded path.
    """
    if not _breaker.allow():
        llm_errors_total.labels(model=model, error_type="circuit_open").inc()
        raise CircuitBreakerOpen("LLM circuit breaker is open (cooldown)")

    start = perf_counter()
    try:
        client = _get_client()
        msg = await client.messages.create(
            model=model,
            max_tokens=1500,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(
            block.text for block in msg.content if block.type == "text"
        )
        _breaker.record_success()
        return text
    except Exception as exc:  # noqa: BLE001 — re-raised after classification
        llm_errors_total.labels(model=model, error_type=_classify(exc)).inc()
        _breaker.record_failure()
        raise
    finally:
        llm_call_duration_seconds.labels(model=model, agent=agent).observe(
            perf_counter() - start
        )
