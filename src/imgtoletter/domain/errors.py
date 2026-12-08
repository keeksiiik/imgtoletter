"""Domain-level errors, mapped to HTTP responses by the API layer."""


class ImgToLetterError(Exception):
    """Base class for all domain errors."""


class InvalidImageError(ImgToLetterError):
    """The payload is not a supported, safely decodable image."""


class UnsupportedImageFormatError(InvalidImageError):
    """The payload is an image, but not in an allowed format."""


class ImageTooLargeError(InvalidImageError):
    """The payload exceeds the configured size or resolution limits."""


class EmptyImageError(InvalidImageError):
    """The image contains no visible strokes."""


class ModelNotLoadedError(ImgToLetterError):
    """No trained model is available for inference."""


class HistoryUnavailableError(ImgToLetterError):
    """Prediction history is disabled or its storage failed."""
