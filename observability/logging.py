"""Structured logging via structlog.

JSON renderer in production (machine-parseable for log aggregation), a coloured
console renderer in development. Every entry is automatically enriched with the
``workflow_id`` / ``ticker`` / ``agent_type`` / ``correlation_id`` bound into
the contextvar-backed context, so a single grep pulls one run's whole story.
"""

from __future__ import annotations

import logging
from typing import Any

import structlog

_configured = False


def configure_logging(*, level: str = "INFO", json_logs: bool = False) -> None:
    """Idempotently configure structlog + the stdlib root logger.

    Args:
        level: Minimum level (DEBUG for activity I/O, INFO for transitions).
        json_logs: Emit JSON (production) vs. a console renderer (dev).
    """
    global _configured

    logging.basicConfig(
        format="%(message)s",
        level=getattr(logging, level.upper(), logging.INFO),
    )

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    renderer: Any = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer()
    )

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )
    _configured = True


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Return a bound logger, configuring with defaults on first use."""
    if not _configured:
        configure_logging()
    return structlog.get_logger(name)


def bind(**kwargs: Any) -> None:
    """Bind correlation fields (workflow_id, ticker, …) into the context so
    every subsequent log line in this task carries them."""
    structlog.contextvars.bind_contextvars(**kwargs)


def clear() -> None:
    """Clear the bound context (call at the end of a request/activity)."""
    structlog.contextvars.clear_contextvars()
