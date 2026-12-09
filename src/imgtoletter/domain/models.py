"""Domain value objects."""

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Metadata describing a trained classifier."""

    version: str
    mode: str  # always "all"; kept so existing metadata.json files still load
    dataset: str
    trained_at: datetime
    accuracy: float
    macro_f1: float
    n_features: int
    classes: tuple[str, ...]
    sklearn_version: str
    best_params: dict[str, str | float]


@dataclass(frozen=True, slots=True)
class Candidate:
    """One possible class with its probability."""

    label: str
    probability: float


@dataclass(frozen=True, slots=True)
class Prediction:
    """Result of classifying one image."""

    label: str
    confidence: float
    candidates: tuple[Candidate, ...]
    uncertain: bool
    model_version: str
    image_sha256: str
    probabilities: tuple[Candidate, ...] = ()  # all classes, in model class order


@dataclass(frozen=True, slots=True)
class HistoryRecord:
    """A stored prediction."""

    id: UUID
    created_at: datetime
    prediction: Prediction
