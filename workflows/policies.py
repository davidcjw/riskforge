"""Activity retry policies and timeouts — one place, imported by all workflows.

Pure module (only ``timedelta`` + Temporal's ``RetryPolicy``), so it is safe to
import inside the Workflow sandbox. Every activity gets an *explicit* retry
policy here rather than relying on Temporal's defaults — the policies encode the
failure character of each dependency:

* LLM      — slow, rate-limited: few attempts, exponential backoff to 30s.
* Market   — flaky third-party (yfinance): more attempts, fast retries.
* Memory   — local infra (Redis/Dynamo): few attempts, sub-second retries.
"""

from __future__ import annotations

from datetime import timedelta

from temporalio.common import RetryPolicy

LLM_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(seconds=2),
    backoff_coefficient=2.0,
    maximum_interval=timedelta(seconds=30),
)

MARKET_RETRY = RetryPolicy(
    maximum_attempts=5,
    initial_interval=timedelta(seconds=1),
)

MEMORY_RETRY = RetryPolicy(
    maximum_attempts=3,
    initial_interval=timedelta(milliseconds=500),
)

CHILD_RETRY = RetryPolicy(maximum_attempts=2)

# start-to-close timeouts. LLM is generous to accommodate the breaker cooldown.
LLM_TIMEOUT = timedelta(seconds=120)
MARKET_TIMEOUT = timedelta(seconds=60)
MEMORY_TIMEOUT = timedelta(seconds=30)

# Heartbeat timeout for activities that emit heartbeats (>10s work).
HEARTBEAT = timedelta(seconds=30)
