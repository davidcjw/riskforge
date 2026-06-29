"""Working memory — a Redis-backed scratchpad scoped to a single workflow run.

Each specialist writes its partial result here as it finishes, so agents (and a
human inspecting the run) can read each other's intermediate output mid-flight.

Boundary note: this is *working* memory — ephemeral, run-scoped, 24h TTL. It is
deliberately distinct from episodic memory (DynamoDB), which is the durable,
cross-session store. The Workflow never touches Redis directly; only the memory
activities do, keeping Workflow code deterministic.
"""

from __future__ import annotations

import json
from typing import Any

import redis.asyncio as redis

_TTL_SECONDS = 24 * 60 * 60  # 24h


def _key(workflow_id: str) -> str:
    return f"riskforge:workflow:{workflow_id}:memory"


class WorkingMemory:
    """Async Redis wrapper. One hash per workflow run; one field per agent."""

    def __init__(self, url: str) -> None:
        self._client = redis.from_url(url, decode_responses=True)

    async def write(self, workflow_id: str, field: str, value: Any) -> None:
        """Store ``value`` (any JSON-serialisable object) under ``field`` and
        refresh the 24h TTL on the run's scratchpad."""
        key = _key(workflow_id)
        await self._client.hset(key, field, json.dumps(value))
        await self._client.expire(key, _TTL_SECONDS)

    async def read(self, workflow_id: str, field: str) -> Any | None:
        raw = await self._client.hget(_key(workflow_id), field)
        return json.loads(raw) if raw is not None else None

    async def read_all(self, workflow_id: str) -> dict[str, Any]:
        raw = await self._client.hgetall(_key(workflow_id))
        return {k: json.loads(v) for k, v in raw.items()}

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except Exception:
            return False
