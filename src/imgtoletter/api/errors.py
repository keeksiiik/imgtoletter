"""Mapping of domain errors to RFC 7807 responses."""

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

_STATUS: tuple[tuple[type[ImgToLetterError], int, str], ...] = (
    (ImageTooLargeError, 413, "Image too large"),
    (UnsupportedImageFormatError, 415, "Unsupported image format"),
    (EmptyImageError, 422, "Empty image"),
    (InvalidImageError, 422, "Invalid image"),
    (ModelNotLoadedError, 503, "Model not available"),
    (HistoryUnavailableError, 503, "History not available"),
)


def _problem_for(exc: ImgToLetterError) -> Problem:
    for error_type, status, title in _STATUS:
        if isinstance(exc, error_type):
            return Problem(title=title, status=status, detail=str(exc))
    return Problem(title="Internal error", status=500, detail="unexpected error")


async def _handle(_: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ImgToLetterError)  # noqa: S101
    problem = _problem_for(exc)
    return JSONResponse(
        problem.model_dump(), status_code=problem.status, media_type="application/problem+json"
    )


def register_error_handlers(app: FastAPI) -> None:
    """Register the domain error handler on the application."""
    app.add_exception_handler(ImgToLetterError, _handle)
