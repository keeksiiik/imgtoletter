"""Ports (interfaces) implemented by adapters."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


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
