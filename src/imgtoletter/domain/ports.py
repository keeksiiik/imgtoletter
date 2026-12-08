"""Ports (interfaces) implemented by adapters."""

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from imgtoletter.domain.models import HistoryRecord, ModelInfo, Prediction


class ImagePreprocessor(Protocol):
    """Turns raw image bytes into a model-ready feature vector."""

    def to_features(self, raw: bytes) -> NDArray[np.float64]:
        """Convert encoded image bytes to a flat feature vector.

        Args:
            raw: Encoded image (PNG or JPEG).

        Returns:
            One-dimensional float vector with values in the model's feature range.

        Raises:
            InvalidImageError: If the payload cannot be decoded or is not allowed.
            EmptyImageError: If the image has no visible strokes.
        """
        ...


class Classifier(Protocol):
    """Predicts class probabilities for feature vectors."""

    @property
    def info(self) -> ModelInfo:
        """Metadata of the underlying model."""
        ...

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return class probabilities.

        Args:
            features: Array of shape ``(n_samples, n_features)``.

        Returns:
            Array of shape ``(n_samples, n_classes)`` whose rows sum to one.
        """
        ...


class HistoryRepository(Protocol):
    """Stores and lists past predictions."""

    async def add(self, prediction: Prediction) -> None:
        """Persist a prediction.

        Raises:
            HistoryUnavailableError: If the storage fails.
        """
        ...

    async def list(self, limit: int, offset: int) -> Sequence[HistoryRecord]:
        """Return records, newest first.

        Raises:
            HistoryUnavailableError: If the storage fails.
        """
        ...

    async def count(self) -> int:
        """Return the total number of stored records.

        Raises:
            HistoryUnavailableError: If the storage fails.
        """
        ...
