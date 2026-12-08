import io
from datetime import UTC, datetime

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from imgtoletter.domain.models import ModelInfo


def make_info(version: str = "test-1") -> ModelInfo:
    return ModelInfo(
        version=version,
        dataset="digits",
        trained_at=datetime(2026, 1, 1, tzinfo=UTC),
        accuracy=0.98,
        macro_f1=0.98,
        n_features=64,
        classes=tuple(range(10)),
        sklearn_version="0",
        best_params={},
    )


class StubClassifier:
    """Always predicts ``label`` with the given confidence."""

    def __init__(self, label: int = 7, confidence: float = 0.9) -> None:
        self._label = label
        self._confidence = confidence
        self.info = make_info()

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        rest = (1 - self._confidence) / 9
        row = np.full(10, rest)
        row[self._label] = self._confidence
        return np.tile(row, (len(np.atleast_2d(features)), 1))


def digit_png(pixels: NDArray[np.float64], size: int = 64) -> bytes:
    """Render an 8x8 digits sample (0..16) as a white-on-black PNG."""
    img = Image.fromarray((pixels.reshape(8, 8) / 16 * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.resize((size, size), Image.Resampling.NEAREST).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def stub() -> StubClassifier:
    return StubClassifier()
