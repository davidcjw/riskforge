"""Shared pytest fixtures.

Ensures tests never observe real credentials or config from the developer's
shell environment. ``config.Settings`` (pydantic-settings ``BaseSettings``)
reads from the OS environment in addition to ``.env`` — passing
``_env_file=None`` only disables the dotenv source, so a test author who wants
"empty defaults" can still get real secrets if they happen to be exported.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from collections.abc import Iterator

import pytest

import config

# Marker on the ephemeral dev-server binary that ``WorkflowEnvironment.start_local``
# spawns (e.g. ``.../temporal-sdk-python-1.29.0 server start-dev ...``). Matching on
# this avoids touching any long-lived ``temporal`` server the developer runs.
_TEMPORAL_DEV_SERVER_MARKER = "temporal-sdk-python"


def _temporal_dev_server_pids() -> set[int]:
    """PIDs of ephemeral Temporal dev servers currently running (best effort)."""
    try:
        out = subprocess.run(
            ["ps", "-axo", "pid=,command="],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return set()  # ps unavailable (e.g. unusual CI image) — nothing to reap
    pids: set[int] = set()
    for line in out.splitlines():
        line = line.strip()
        if _TEMPORAL_DEV_SERVER_MARKER not in line or "server start-dev" not in line:
            continue
        pid_str, _, _ = line.partition(" ")
        if pid_str.isdigit():
            pids.add(int(pid_str))
    return pids


@pytest.fixture(scope="session", autouse=True)
def _reap_leaked_temporal_servers() -> Iterator[None]:
    """Kill ephemeral Temporal dev servers this session spawned but didn't reap.

    ``WorkflowEnvironment.start_local`` runs a bundled ``server start-dev`` binary
    as a child process; the ``async with`` block normally tears it down. But a
    hard-interrupted run (Ctrl-C mid-test, crash) can orphan it to PID 1, leaving
    a server lingering for days. pytest still runs session finalizers on
    KeyboardInterrupt, so reaping here catches those leaks. (Nothing can catch a
    ``kill -9`` of pytest itself — that remains a manual ``pkill``.)

    Only PIDs that appeared *during* this session are killed, so a dev server
    started outside the test run is left untouched.
    """
    preexisting = _temporal_dev_server_pids()
    yield
    leaked = _temporal_dev_server_pids() - preexisting
    for pid in leaked:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            continue
        except OSError:
            continue
    if not leaked:
        return
    time.sleep(0.5)  # give SIGTERM a moment before escalating
    for pid in leaked:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass  # already gone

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
