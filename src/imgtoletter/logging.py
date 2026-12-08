"""Logging configuration."""

import logging


def configure_logging(level: str = "INFO") -> None:
    """Configure root logging with a single stream handler.

    Args:
        level: Logging level name, e.g. ``"INFO"``.
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
