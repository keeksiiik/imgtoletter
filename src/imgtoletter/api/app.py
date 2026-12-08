"""FastAPI application factory."""

from fastapi import FastAPI

from imgtoletter import __version__
from imgtoletter.api.health import router as health_router
from imgtoletter.config import Settings
from imgtoletter.logging import configure_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application.

    Args:
        settings: Optional settings override; loaded from the environment by default.

    Returns:
        Configured FastAPI instance.
    """
    settings = settings or Settings()
    configure_logging(settings.log_level)
    app = FastAPI(title="imgtoletter", version=__version__)
    app.include_router(health_router)
    return app
