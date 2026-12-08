"""OpenTelemetry tracing setup."""

import logging

from fastapi import FastAPI
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
    SpanExporter,
)

logger = logging.getLogger(__name__)


def setup_tracing(app: FastAPI, exporter: SpanExporter | None = None) -> TracerProvider:
    """Instrument the app and return the tracer provider.

    Without an explicit exporter, spans are printed to stdout by the console exporter
    (batched). An explicit exporter (tests, other backends) is used synchronously.

    Args:
        app: Application to instrument; must not have started yet.
        exporter: Optional span exporter.

    Returns:
        The tracer provider; call ``shutdown_tracing`` when the app stops.
    """
    provider = TracerProvider(resource=Resource.create({"service.name": "imgtoletter"}))
    processor = (
        SimpleSpanProcessor(exporter)
        if exporter is not None
        else BatchSpanProcessor(ConsoleSpanExporter())
    )
    provider.add_span_processor(processor)
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    logger.info("OpenTelemetry tracing enabled")
    return provider


def shutdown_tracing(app: FastAPI, provider: TracerProvider) -> None:
    """Remove instrumentation and flush pending spans."""
    FastAPIInstrumentor.uninstrument_app(app)
    provider.shutdown()
