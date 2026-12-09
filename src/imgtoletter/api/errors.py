"""Mapping of errors to RFC 7807 responses."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from imgtoletter.api.schemas import Problem
from imgtoletter.domain.errors import (
    EmptyImageError,
    HistoryUnavailableError,
    ImageTooLargeError,
    ImgToLetterError,
    InvalidImageError,
    ModelNotLoadedError,
    UnsupportedImageFormatError,
)

logger = logging.getLogger(__name__)

_STATUS: tuple[tuple[type[ImgToLetterError], int, str], ...] = (
    (ImageTooLargeError, 413, "Image too large"),
    (UnsupportedImageFormatError, 415, "Unsupported image format"),
    (EmptyImageError, 422, "Empty image"),
    (InvalidImageError, 422, "Invalid image"),
    (ModelNotLoadedError, 503, "Model not available"),
    (HistoryUnavailableError, 503, "History not available"),
)

_INTERNAL = Problem(title="Internal error", status=500, detail="unexpected error")


def _problem_for(exc: ImgToLetterError) -> Problem:
    for error_type, status, title in _STATUS:
        if isinstance(exc, error_type):
            return Problem(title=title, status=status, detail=str(exc))
    return _INTERNAL


def _response(problem: Problem) -> JSONResponse:
    return JSONResponse(
        problem.model_dump(), status_code=problem.status, media_type="application/problem+json"
    )


async def _handle_domain(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ImgToLetterError)  # noqa: S101
    return _response(_problem_for(exc))


async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Last resort: log the bug and answer in the same format, without internals."""
    logger.error("unhandled error on %s %s", request.method, request.url.path, exc_info=exc)
    return _response(_INTERNAL)


def register_error_handlers(app: FastAPI) -> None:
    """Register the error handlers on the application."""
    app.add_exception_handler(ImgToLetterError, _handle_domain)
    app.add_exception_handler(Exception, _handle_unexpected)
