"""Shared pytest fixtures.

Ensures tests never observe real credentials or config from the developer's
shell environment. ``config.Settings`` (pydantic-settings ``BaseSettings``)
reads from the OS environment in addition to ``.env`` — passing
``_env_file=None`` only disables the dotenv source, so a test author who wants
"empty defaults" can still get real secrets if they happen to be exported.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest

import config

# Every env var name that backs a field in config.Settings (kept in sync with
# the ``alias=`` on each Field there).
_SETTINGS_ENV_VARS = [
    "ANTHROPIC_API_KEY",
    "TEMPORAL_HOST",
    "TEMPORAL_NAMESPACE",
    "REDIS_URL",
    "DYNAMODB_ENDPOINT",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_DEFAULT_REGION",
    "ENVIRONMENT",
    "LOG_LEVEL",
    "WORKER_METRICS_PORT",
    "LLM_PROVIDER",
    "CLAUDE_CLI_PATH",
]


@pytest.fixture(autouse=True)
def _isolated_settings_env(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Strip Settings-backing env vars and drop any cached Settings instance."""
    config.get_settings.cache_clear()
    for name in _SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    yield
    config.get_settings.cache_clear()
