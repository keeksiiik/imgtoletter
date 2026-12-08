"""Domain value objects."""

from dataclasses import dataclass
from datetime import datetime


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
