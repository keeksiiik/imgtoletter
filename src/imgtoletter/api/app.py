"""FastAPI application factory."""

import logging
from collections.abc import AsyncIterator, Mapping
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
from imgtoletter.domain.modes import MODES
from imgtoletter.domain.ports import Classifier, HistoryRepository
from imgtoletter.logging import configure_logging
from imgtoletter.telemetry import setup_tracing, shutdown_tracing

logger = logging.getLogger(__name__)


def _load_classifiers(settings: Settings) -> dict[str, Classifier]:
    classifiers: dict[str, Classifier] = {}
    for mode in MODES.values():
        try:
            pipeline, info = load_model(model_path_for(settings.model_dir, mode.name))
        except ModelNotLoadedError as exc:
            logger.warning("mode '%s' unavailable: %s", mode.name, exc)
            continue
        classifiers[mode.name] = SklearnClassifier(pipeline, info)
    return classifiers


def _wire(
    app: FastAPI,
    settings: Settings,
    classifiers: Mapping[str, Classifier] | None,
    history: HistoryRepository | None,
    tracer: Tracer | None,
) -> None:
    """Build the object graph (composition root) and store it on ``app.state``."""
    loaded = dict(classifiers) if classifiers is not None else _load_classifiers(settings)
    app.state.engine = None
    if history is None and settings.history_enabled:
        engine, factory = create_engine_and_factory(settings.database_url)
        app.state.engine = engine
        history = SqlAlchemyHistoryRepository(factory)
    app.state.history = history
    app.state.model_infos = {name: clf.info for name, clf in loaded.items()}
    app.state.predict_use_cases = {
        name: PredictUseCase(
            PillowPreprocessor(
                side=MODES[name].side,
                max_value=MODES[name].max_value,
                max_bytes=settings.max_upload_bytes,
                max_pixels=settings.max_image_pixels,
            ),
            clf,
            settings.confidence_threshold,
            history,
            tracer,
        )
        for name, clf in loaded.items()
    }


def create_app(
    settings: Settings | None = None,
    classifiers: Mapping[str, Classifier] | None = None,
    history: HistoryRepository | None = None,
    span_exporter: SpanExporter | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Optional settings override; loaded from the environment by default.
        classifiers: Optional preloaded classifiers by mode name (used by tests); otherwise
            the models are loaded from ``settings.model_dir`` at startup.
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
        _wire(app, settings, classifiers, history, tracer)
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
