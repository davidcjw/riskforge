"""OpenTelemetry tracing setup.

For local development spans are exported to the console (``OTEL_EXPORTER=console``)
so you can see the full request → workflow → activity tree without standing up a
collector. The same ``TracingInterceptor`` is wired into both the Temporal client
and worker so a single trace spans the API call, the workflow, every child
workflow, and every activity.
"""

from __future__ import annotations

import os

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
)
from opentelemetry.trace import Tracer

_configured = False


def configure_tracing(service_name: str) -> Tracer:
    """Idempotently install a global tracer provider and return a tracer.

    Honours ``OTEL_EXPORTER``: ``console`` (default) prints spans; ``none``
    disables export (spans still created, useful in tests).
    """
    global _configured
    if not _configured:
        provider = TracerProvider(
            resource=Resource.create({"service.name": service_name})
        )
        exporter = os.getenv("OTEL_EXPORTER", "console").lower()
        if exporter == "console":
            provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
        trace.set_tracer_provider(provider)
        _configured = True
    return trace.get_tracer(service_name)


def temporal_interceptor():
    """Return Temporal's OpenTelemetry interceptor.

    Imported lazily so projects/tests without the contrib extra still import this
    module. Attached to both client and worker for end-to-end span propagation.
    """
    from temporalio.contrib.opentelemetry import TracingInterceptor

    return TracingInterceptor(tracer=trace.get_tracer("riskforge"))
