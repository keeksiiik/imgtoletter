"""Model training and evaluation."""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import sklearn
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, GroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from imgtoletter.adapters.ml.augment import augment_images
from imgtoletter.domain.models import ModelInfo
from imgtoletter.domain.modes import DIGITS, RecognitionMode

logger = logging.getLogger(__name__)

DEFAULT_PARAM_GRID: Mapping[str, Sequence[str | float]] = {
    "svc__C": [1.0, 10.0, 100.0],
    "svc__gamma": ["scale", 1e-3, 1e-2],
}
# Letter modes have 33-53 classes and 15-25k samples, so the search is kept small.
LETTERS_PARAM_GRID: Mapping[str, Sequence[str | float]] = {
    "svc__C": [3.0, 10.0, 30.0],
    "svc__gamma": ["scale"],
}
ALL_PARAM_GRID: Mapping[str, Sequence[str | float]] = {
    "svc__C": [3.0, 10.0],
    "svc__gamma": ["scale"],
}
_GRIDS = {"digits": DEFAULT_PARAM_GRID, "letters": LETTERS_PARAM_GRID, "all": ALL_PARAM_GRID}


@dataclass(frozen=True, slots=True)
class TrainedModel:
    """A fitted pipeline together with its evaluation metadata."""

    pipeline: Pipeline
    info: ModelInfo


def _pipeline(*, probability: bool) -> Pipeline:
    return Pipeline(
        [("scaler", StandardScaler()), ("svc", SVC(kernel="rbf", probability=probability))]
    )


def train_model(
    features: NDArray[np.float64],
    labels: NDArray[np.str_],
    *,
    mode: RecognitionMode = DIGITS,
    dataset: str | None = None,
    param_grid: Mapping[str, Sequence[str | float]] | None = None,
    cv: int = 5,
    augment: bool | None = None,
    test_size: float = 0.2,
    seed: int = 42,
) -> TrainedModel:
    """Train an RBF-SVM with grid search and evaluate it on a held-out split.

    Hyper-parameters are searched with ``probability=False`` (faster); the best
    configuration is then refitted on the training split with probability estimates.

    Args:
        features: Feature matrix ``(n_samples, n_features)``.
        labels: String class labels.
        mode: Recognition mode the model is trained for.
        dataset: Dataset name stored in the metadata; defaults to the mode name.
        param_grid: Grid for ``GridSearchCV``; defaults depend on the mode.
        cv: Number of cross-validation folds.
        augment: Augment the training split with shifted and thickened copies; defaults to
            true for digits only (the letters are real handwriting). Only the
            training split is augmented and folds are grouped by source image, so the
            held-out metrics stay honest.
        test_size: Fraction of data held out for the final evaluation.
        seed: Random seed for the split.

    Returns:
        The fitted pipeline and its metadata.
    """
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=test_size, stratify=labels, random_state=seed
    )
    do_augment = mode is DIGITS if augment is None else augment
    groups = np.arange(len(y_train), dtype=np.int64)
    if do_augment:
        x_train, y_train, groups = augment_images(x_train, y_train)
    grid = dict(param_grid or _GRIDS.get(mode.name, LETTERS_PARAM_GRID))
    search = GridSearchCV(_pipeline(probability=False), grid, cv=GroupKFold(cv), n_jobs=-1)
    search.fit(x_train, y_train, groups=groups)
    best = {str(k): v for k, v in search.best_params_.items()}
    logger.info("best params %s (cv accuracy %.4f)", best, search.best_score_)

    final = _pipeline(probability=True).set_params(**best)
    final.fit(x_train, y_train)
    predicted = final.predict(x_test)
    accuracy = float(accuracy_score(y_test, predicted))
    macro_f1 = float(f1_score(y_test, predicted, average="macro"))
    trained_at = datetime.now(UTC)
    info = ModelInfo(
        version=f"svc-{mode.name}-{trained_at:%Y%m%d%H%M%S}",
        mode=mode.name,
        dataset=dataset or mode.name,
        trained_at=trained_at,
        accuracy=accuracy,
        macro_f1=macro_f1,
        n_features=int(features.shape[1]),
        classes=tuple(str(c) for c in final.classes_),
        sklearn_version=sklearn.__version__,
        best_params=best,
    )
    logger.info("test accuracy %.4f, macro-F1 %.4f", accuracy, macro_f1)
    return TrainedModel(pipeline=final, info=info)
