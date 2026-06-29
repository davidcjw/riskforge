"""Prometheus metrics.

Metrics are recorded in whichever process does the work: LLM latency/errors and
workflow-active live in the **Worker** (where activities run); request counts on
the **API**. Each process exposes its own ``/metrics`` and Prometheus scrapes
both (see ``prometheus/prometheus.yml``). They share this module's definitions
so names/labels never drift between processes.
"""

from __future__ import annotations

import threading

from prometheus_client import Counter, Gauge, Histogram, start_http_server

# Total analyses by terminal status (started | completed | failed | degraded).
analysis_total = Counter(
    "riskforge_analysis_total",
    "Total portfolio analyses by status",
    ["status"],
)

# LLM call latency, labelled by model and the agent that made the call.
llm_call_duration_seconds = Histogram(
    "riskforge_llm_call_duration_seconds",
    "Anthropic API call latency in seconds",
    ["model", "agent"],
    buckets=(0.25, 0.5, 1, 2, 4, 8, 16, 30, 60),
)

# LLM errors, labelled by model and a coarse error type.
llm_errors_total = Counter(
    "riskforge_llm_errors_total",
    "Anthropic API errors",
    ["model", "error_type"],
)

# Token usage by model, agent, and token type (input | output | cache_read |
# cache_creation). For the claude_cli provider these include Claude Code context
# tokens (mostly cached), so look at input/output to size the analysis itself.
llm_tokens_total = Counter(
    "riskforge_llm_tokens_total",
    "LLM tokens consumed",
    ["model", "agent", "type"],
)

# Standard-rate cost (USD) from input+output tokens. Real API credits in
# "anthropic" mode; an API-equivalent estimate in "claude_cli" mode (which spends
# subscription usage, not credits).
llm_cost_usd_total = Counter(
    "riskforge_llm_cost_usd_total",
    "LLM standard-rate cost in USD (input+output)",
    ["model", "agent"],
)

# Currently-running RiskWorkflow executions on this worker.
workflow_active = Gauge(
    "riskforge_workflow_active",
    "RiskWorkflow executions currently in flight on this worker",
)

# --------------------------------------------------------------------------- #
# Worker-local active-workflow accounting.                                     #
#                                                                             #
# Tracking a *set* of in-flight workflow ids (rather than a bare inc/dec) makes #
# the gauge idempotent under Temporal's at-least-once activity delivery: a      #
# retried "start"/"end" activity adds/removes the same id and the gauge stays   #
# correct.                                                                      #
# --------------------------------------------------------------------------- #
_active_ids: set[str] = set()
_active_lock = threading.Lock()


def mark_workflow_active(workflow_id: str) -> None:
    with _active_lock:
        _active_ids.add(workflow_id)
        workflow_active.set(len(_active_ids))


def mark_workflow_inactive(workflow_id: str) -> None:
    with _active_lock:
        _active_ids.discard(workflow_id)
        workflow_active.set(len(_active_ids))


def start_metrics_server(port: int) -> None:
    """Start the Worker's Prometheus HTTP endpoint (no-op if already running)."""
    start_http_server(port)
