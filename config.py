"""Centralised configuration for RiskForge.

All knobs are read from the environment exactly once at process start (Pydantic
``BaseSettings``) so that nothing in the codebase reaches for ``os.environ``
directly and no secret is ever hard-coded.

This module is imported by the **process boundaries** (API gateway, Temporal
worker, activities) — never by Workflow code, which must stay deterministic and
side-effect free. Reading the environment is a side effect, so the Workflow
sandbox is deliberately kept away from it.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# The single Temporal task queue every Workflow and Worker rendezvous on. Kept
# here (a plain constant, no I/O) so Workflow code can import it without pulling
# in the rest of the settings machinery.
TASK_QUEUE = "riskforge-task-queue"

# Model routing. Reasoning-heavy work (task decomposition, final risk synthesis)
# goes to Sonnet; fast/cheap work (market summarisation, sentiment tagging) goes
# to Haiku. These are the exact, current model IDs — do not append date suffixes.
MODEL_REASONING = "claude-sonnet-4-6"
MODEL_FAST = "claude-haiku-4-5-20251001"

# Standard per-1M-token pricing (USD): (input_rate, output_rate). Used to turn
# token usage into a cost metric. Cache tokens are excluded — the API path does
# not enable prompt caching, and for the claude_cli provider the cache is Claude
# Code context overhead billed to your subscription, not API credits.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    MODEL_REASONING: (3.0, 15.0),
    MODEL_FAST: (1.0, 5.0),
}

# DynamoDB table names (episodic memory + dead-letter queue).
REPORTS_TABLE = "riskforge-reports"
DLQ_TABLE = "riskforge-dlq"


class Settings(BaseSettings):
    """Process-wide settings, populated from the environment / ``.env``."""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Anthropic ---------------------------------------------------------
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # --- Temporal ----------------------------------------------------------
    temporal_host: str = Field(default="localhost:7233", alias="TEMPORAL_HOST")
    temporal_namespace: str = Field(default="default", alias="TEMPORAL_NAMESPACE")

    # --- Redis (working memory) -------------------------------------------
    redis_url: str = Field(default="redis://localhost:6379", alias="REDIS_URL")

    # --- DynamoDB via LocalStack (episodic memory) ------------------------
    dynamodb_endpoint: str = Field(
        default="http://localhost:4566", alias="DYNAMODB_ENDPOINT"
    )
    aws_access_key_id: str = Field(default="test", alias="AWS_ACCESS_KEY_ID")
    aws_secret_access_key: str = Field(default="test", alias="AWS_SECRET_ACCESS_KEY")
    aws_default_region: str = Field(default="us-east-1", alias="AWS_DEFAULT_REGION")

    # --- API auth (shared secret for mutating routes) ----------------------
    # A shared secret required in the ``x-api-key`` header on every mutating /
    # trigger route (start / cancel an analysis, and — once merged — sync / run a
    # portfolio). Read/health routes stay open. Fail-closed: if this is unset the
    # mutating routes reject every request unless ``allow_unauth`` is set.
    api_key: str = Field(default="", alias="RISKFORGE_API_KEY")
    # Escape hatch for local development only: when true and ``api_key`` is unset,
    # the mutating routes stay open (their pre-auth behaviour). Never set this in
    # a deployed/public environment.
    allow_unauth: bool = Field(default=False, alias="RISKFORGE_ALLOW_UNAUTH")

    # --- Runtime -----------------------------------------------------------
    environment: str = Field(default="development", alias="ENVIRONMENT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    # Port the Worker exposes its Prometheus metrics on (the API serves its own
    # on ``/metrics``; metrics are recorded in whichever process does the work).
    worker_metrics_port: int = Field(default=9001, alias="WORKER_METRICS_PORT")

    # --- LLM provider -----------------------------------------------------
    # "anthropic" → metered Anthropic API (needs ANTHROPIC_API_KEY).
    # "claude_cli" → shell out to the local `claude -p` CLI (billed against your
    #   Claude subscription, no API credits). The worker must run where the
    #   `claude` CLI + its auth exist (i.e. on the host, not in the container).
    llm_provider: str = Field(default="anthropic", alias="LLM_PROVIDER")
    claude_cli_path: str = Field(default="claude", alias="CLAUDE_CLI_PATH")

    @property
    def llm_enabled(self) -> bool:
        """Whether real LLM calls are possible for the configured provider.

        When the provider is unavailable (no API key, or CLI mode off) the LLM
        activities short-circuit to the degraded path (confidence=0) instead of
        failing — the graceful-degradation contract that lets the durability demo
        run with no credentials at all.
        """
        if self.llm_provider == "claude_cli":
            return True
        return bool(self.anthropic_api_key)

    @property
    def is_production(self) -> bool:
        return self.environment.lower() in {"production", "prod"}


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
