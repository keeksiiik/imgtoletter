"""Predict use case."""

import asyncio
import hashlib
import logging

import numpy as np

from imgtoletter.domain.errors import HistoryUnavailableError
from imgtoletter.domain.models import Prediction
from imgtoletter.domain.ports import Classifier, HistoryRepository, ImagePreprocessor

logger = logging.getLogger(__name__)


class PredictUseCase:
    """Classifies an image and optionally records the result."""

    def __init__(
        self,
        preprocessor: ImagePreprocessor,
        classifier: Classifier,
        confidence_threshold: float,
        history: HistoryRepository | None = None,
    ) -> None:
        """Create the use case.

        Args:
            preprocessor: Converts raw image bytes to features.
            classifier: Produces class probabilities.
            confidence_threshold: Below this confidence a result is flagged uncertain.
            history: Optional repository the predictions are written to (best effort).
        """
        self._preprocessor = preprocessor
        self._classifier = classifier
        self._threshold = confidence_threshold
        self._history = history

    async def execute(self, raw: bytes) -> Prediction:
        """Classify an encoded image.

        CPU-bound work runs in a worker thread so the event loop stays responsive.

        Args:
            raw: Encoded PNG/JPEG bytes.

        Returns:
            The prediction.

        Raises:
            InvalidImageError: If the image is rejected by the preprocessor.
        """
        prediction = await asyncio.to_thread(self._predict, raw)
        if self._history is not None:
            try:
                await self._history.add(prediction)
            except HistoryUnavailableError:
                logger.warning("could not store prediction in history", exc_info=True)
        return prediction

    def _predict(self, raw: bytes) -> Prediction:
        features = self._preprocessor.to_features(raw)
        proba = self._classifier.predict_proba(features)[0]
        index = int(np.argmax(proba))
        confidence = float(proba[index])
        info = self._classifier.info
        logger.info("predicted %s (%.3f) with %s", info.classes[index], confidence, info.version)
        return Prediction(
            label=info.classes[index],
            confidence=confidence,
            probabilities=tuple(float(p) for p in proba),
            uncertain=confidence < self._threshold,
            model_version=info.version,
            image_sha256=hashlib.sha256(raw).hexdigest(),
        )
