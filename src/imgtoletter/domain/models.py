"""Domain value objects."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Metadata describing a trained classifier."""

    version: str
    dataset: str
    trained_at: datetime
    accuracy: float
    macro_f1: float
    n_features: int
    classes: tuple[int, ...]
    sklearn_version: str
    best_params: dict[str, str | float]


@dataclass(frozen=True, slots=True)
class Prediction:
    """Result of classifying one image."""

    label: int
    confidence: float
    probabilities: tuple[float, ...]
    uncertain: bool
    model_version: str
    image_sha256: str


@dataclass(frozen=True, slots=True)
class HistoryRecord:
    """A stored prediction."""

    id: UUID
    created_at: datetime
    prediction: Prediction
