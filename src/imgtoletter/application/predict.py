"""Predict use case."""

import asyncio
import hashlib
import logging

import numpy as np
from opentelemetry import trace
from opentelemetry.trace import Tracer

from imgtoletter.domain.errors import HistoryUnavailableError
from imgtoletter.domain.models import Candidate, Prediction
from imgtoletter.domain.ports import Classifier, HistoryRepository, ImagePreprocessor

logger = logging.getLogger(__name__)

_TOP_N = 3


class PredictUseCase:
    """Classifies an image and optionally records the result."""

    def __init__(
        self,
        preprocessor: ImagePreprocessor,
        classifier: Classifier,
        confidence_threshold: float,
        history: HistoryRepository | None = None,
        tracer: Tracer | None = None,
    ) -> None:
        """Create the use case.

        Args:
            preprocessor: Converts raw image bytes to features.
            classifier: Produces class probabilities.
            confidence_threshold: Below this confidence a result is flagged uncertain.
            history: Optional repository the predictions are written to (best effort).
            tracer: Optional OpenTelemetry tracer; a no-op tracer by default.
        """
        self._preprocessor = preprocessor
        self._classifier = classifier
        self._threshold = confidence_threshold
        self._history = history
        self._tracer = tracer or trace.get_tracer(__name__)

    async def execute(self, raw: bytes) -> Prediction:
        """Classify an encoded image.

        CPU-bound work runs in a worker thread so the event loop stays responsive.

        Args:
            raw: Encoded PNG/JPEG/HEIC bytes.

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
        with self._tracer.start_as_current_span("predict") as span:
            prediction = self._classify(raw)
            span.set_attribute("prediction.label", prediction.label)
            span.set_attribute("prediction.confidence", prediction.confidence)
            return prediction

    def _classify(self, raw: bytes) -> Prediction:
        features = self._preprocessor.to_features(raw)
        proba = self._classifier.predict_proba(features)[0]
        info = self._classifier.info
        order = np.argsort(proba)[::-1][:_TOP_N]
        candidates = tuple(Candidate(info.classes[i], float(proba[i])) for i in order)
        best = candidates[0]
        logger.info("predicted %s (%.3f) with %s", best.label, best.probability, info.version)
        return Prediction(
            label=best.label,
            confidence=best.probability,
            candidates=candidates,
            uncertain=best.probability < self._threshold,
            model_version=info.version,
            image_sha256=hashlib.sha256(raw).hexdigest(),
            probabilities=tuple(
                Candidate(c, float(p)) for c, p in zip(info.classes, proba, strict=True)
            ),
        )
