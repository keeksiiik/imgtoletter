"""Classifier port implementation backed by a fitted sklearn pipeline."""

from typing import override

import numpy as np
from numpy.typing import NDArray
from sklearn.pipeline import Pipeline

from imgtoletter.domain.models import ModelInfo
from imgtoletter.domain.ports import Classifier


class SklearnClassifier(Classifier):
    """Wraps a fitted pipeline that supports ``predict_proba``."""

    def __init__(self, pipeline: Pipeline, info: ModelInfo) -> None:
        """Create the classifier.

        Args:
            pipeline: Fitted sklearn pipeline.
            info: Model metadata.
        """
        self._pipeline = pipeline
        self._info = info

    @property
    @override
    def info(self) -> ModelInfo:
        return self._info

    @override
    def predict_proba(self, features: NDArray[np.float64]) -> NDArray[np.float64]:
        proba: NDArray[np.float64] = self._pipeline.predict_proba(np.atleast_2d(features))
        return proba
