"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.trace import Tracer

from imgtoletter import __version__
from imgtoletter.adapters.ml.model_store import load_model, model_path_for
from imgtoletter.adapters.ml.sklearn_classifier import SklearnClassifier
from imgtoletter.adapters.persistence.repository import SqlAlchemyHistoryRepository
from imgtoletter.adapters.persistence.session import create_engine_and_factory
from imgtoletter.adapters.preprocessing.pillow_preprocessor import PillowPreprocessor
from imgtoletter.api.errors import register_error_handlers
from imgtoletter.api.health import router as health_router
from imgtoletter.api.routes import router as api_router
from imgtoletter.api.ui import router as ui_router
from imgtoletter.application.predict import PredictUseCase
from imgtoletter.config import Settings
from imgtoletter.domain.errors import ModelNotLoadedError
from imgtoletter.domain.model_spec import IMAGE_SIDE, MAX_VALUE, MODEL_NAME
from imgtoletter.domain.ports import Classifier, HistoryRepository
from imgtoletter.logging import configure_logging
from imgtoletter.telemetry import setup_tracing, shutdown_tracing

logger = logging.getLogger(__name__)


def _load_classifier(settings: Settings) -> Classifier | None:
    try:
        pipeline, info = load_model(model_path_for(settings.model_dir, MODEL_NAME))
    except ModelNotLoadedError as exc:
        logger.warning("model unavailable: %s", exc)
        return None
    return SklearnClassifier(pipeline, info)


def _wire(
    app: FastAPI,
    settings: Settings,
    classifier: Classifier | None,
    history: HistoryRepository | None,
    tracer: Tracer | None,
) -> None:
    """Build the object graph (composition root) and store it on ``app.state``."""
    loaded = classifier if classifier is not None else _load_classifier(settings)
    app.state.engine = None
    if history is None and settings.history_enabled:
        engine, factory = create_engine_and_factory(settings.database_url)
        app.state.engine = engine
        history = SqlAlchemyHistoryRepository(factory)
    app.state.history = history
    app.state.model_info = None
    app.state.predict_use_case = None
    if loaded is None:
        return
    app.state.model_info = loaded.info
    app.state.predict_use_case = PredictUseCase(
        PillowPreprocessor(
            side=IMAGE_SIDE,
            max_value=MAX_VALUE,
            max_bytes=settings.max_upload_bytes,
            max_pixels=settings.max_image_pixels,
        ),
        loaded,
        settings.confidence_threshold,
        history,
        tracer,
    )


def create_app(
    settings: Settings | None = None,
    classifier: Classifier | None = None,
    history: HistoryRepository | None = None,
    span_exporter: SpanExporter | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Optional settings override; loaded from the environment by default.
        classifier: Optional preloaded classifier (used by tests); otherwise the model is
            loaded from ``settings.model_dir`` at startup.
        history: Optional history repository (used by tests); otherwise created from
            ``settings`` when ``history_enabled`` is true.
        span_exporter: Optional OpenTelemetry exporter (tests); implies tracing is enabled.

    Returns:
        Configured FastAPI instance.
    """
    settings = settings or Settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        _wire(app, settings, classifier, history, tracer)
        yield
        if provider is not None:
            shutdown_tracing(app, provider)
        if app.state.engine is not None:
            await app.state.engine.dispose()

    app = FastAPI(title="imgtoletter", version=__version__, lifespan=lifespan)
    provider = setup_tracing(app, span_exporter) if settings.otel_enabled or span_exporter else None
    tracer = provider.get_tracer("imgtoletter") if provider else None
    app.state.settings = settings
    register_error_handlers(app)
    app.include_router(health_router)
    app.include_router(api_router)
    app.include_router(ui_router)
    return app
