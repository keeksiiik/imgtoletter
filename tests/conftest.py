import io
from collections.abc import AsyncIterator
from datetime import UTC, datetime

import numpy as np
import pytest
from numpy.typing import NDArray
from PIL import Image

from imgtoletter.adapters.persistence.repository import SqlAlchemyHistoryRepository
from imgtoletter.domain.models import Candidate, ModelInfo, Prediction


def make_prediction(
    label: str = "3", confidence: float = 0.9, sha: str = "a" * 64, mode: str = "digits"
) -> Prediction:
    return Prediction(
        label=label,
        confidence=confidence,
        candidates=(Candidate(label, confidence), Candidate("0", 0.05), Candidate("1", 0.03)),
        uncertain=False,
        mode=mode,
        model_version="test-1",
        image_sha256=sha,
    )


def make_info(version: str = "test-1", mode: str = "digits") -> ModelInfo:
    classes = tuple("0123456789") if mode == "digits" else tuple("АБВГДЕЖЗИЙ")
    return ModelInfo(
        version=version,
        mode=mode,
        dataset=mode,
        trained_at=datetime(2026, 1, 1, tzinfo=UTC),
        accuracy=0.98,
        macro_f1=0.98,
        n_features=64,
        classes=classes,
        sklearn_version="0",
        best_params={},
    )


class StubClassifier:
    """Always predicts ``label`` with the given confidence."""

    def __init__(self, label: str = "7", confidence: float = 0.9, mode: str = "digits") -> None:
        self.info = make_info(mode=mode)
        self._index = self.info.classes.index(label)
        self._confidence = confidence

    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        n = len(self.info.classes)
        row = np.full(n, (1 - self._confidence) / (n - 1))
        row[self._index] = self._confidence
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


@pytest.fixture
async def history_repo(tmp_path: object) -> AsyncIterator[SqlAlchemyHistoryRepository]:
    """History repository on a temporary SQLite file (schema from ORM metadata)."""
    from pathlib import Path

    from imgtoletter.adapters.persistence.models import Base
    from imgtoletter.adapters.persistence.repository import SqlAlchemyHistoryRepository
    from imgtoletter.adapters.persistence.session import create_engine_and_factory

    assert isinstance(tmp_path, Path)
    engine, factory = create_engine_and_factory(f"sqlite+aiosqlite:///{tmp_path / 'h.db'}")
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield SqlAlchemyHistoryRepository(factory)
    await engine.dispose()
