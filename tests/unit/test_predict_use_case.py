import hashlib

import numpy as np
import pytest
from numpy.typing import NDArray

from imgtoletter.application.predict import PredictUseCase
from imgtoletter.domain.errors import InvalidImageError
from imgtoletter.domain.models import Prediction
from tests.conftest import StubClassifier


class FakePreprocessor:
    def to_features(self, raw: bytes) -> NDArray[np.float64]:
        if raw == b"bad":
            raise InvalidImageError("bad")
        return np.zeros(64)


class FakeHistory:
    def __init__(self) -> None:
        self.items: list[Prediction] = []

    async def add(self, prediction: Prediction) -> None:
        self.items.append(prediction)


async def test_execute_returns_prediction_and_records_history() -> None:
    history = FakeHistory()
    use_case = PredictUseCase(FakePreprocessor(), StubClassifier("3", 0.8), 0.5, history)
    result = await use_case.execute(b"img")
    assert result.label == "3"
    assert result.mode == "digits"
    assert result.candidates[0].label == "3"
    assert len(result.candidates) == 3
    assert result.confidence == pytest.approx(0.8)
    assert not result.uncertain
    assert result.image_sha256 == hashlib.sha256(b"img").hexdigest()
    assert history.items == [result]


@pytest.mark.parametrize(("confidence", "uncertain"), [(0.4, True), (0.5, False), (0.9, False)])
async def test_threshold_flags_uncertain(confidence: float, uncertain: bool) -> None:
    use_case = PredictUseCase(FakePreprocessor(), StubClassifier("1", confidence), 0.5)
    assert (await use_case.execute(b"img")).uncertain is uncertain


async def test_errors_propagate_and_history_untouched() -> None:
    history = FakeHistory()
    use_case = PredictUseCase(FakePreprocessor(), StubClassifier(), 0.5, history)
    with pytest.raises(InvalidImageError):
        await use_case.execute(b"bad")
    assert history.items == []
