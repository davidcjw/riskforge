"""Shared helpers for activities (impure, worker-side).

* ``idempotency_key`` — every activity derives a stable key from
  ``workflow_id + activity_name`` and logs it. For pure-read or LLM activities
  this is observability only; for the DynamoDB persist it is the actual write key
  (so a retried persist overwrites rather than duplicates) — see
  ``memory/episodic_memory.py``.
* ``bind_log_context`` — binds workflow_id / activity / ticker into the structlog
  context so every line from an activity is correlated.
"""

from __future__ import annotations

from temporalio import activity

from observability.logging import bind, get_logger

log = get_logger("riskforge.activity")


def idempotency_key() -> str:
    info = activity.info()
    return f"{info.workflow_id}:{info.activity_type}"


def bind_log_context(ticker: str | None = None) -> str:
    """Bind correlation fields, log the activity start, and return the
    idempotency key."""
    info = activity.info()
    key = f"{info.workflow_id}:{info.activity_type}"
    bind(
        workflow_id=info.workflow_id,
        activity=info.activity_type,
        attempt=info.attempt,
        idempotency_key=key,
        **({"ticker": ticker} if ticker else {}),
    )
    log.debug("activity_start", idempotency_key=key)
    return key
