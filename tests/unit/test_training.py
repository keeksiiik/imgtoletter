import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from imgtoletter.adapters.ml.datasets import load_digits_dataset
from imgtoletter.adapters.ml.model_store import load_model, save_model
from imgtoletter.adapters.ml.sklearn_classifier import SklearnClassifier
from imgtoletter.adapters.ml.trainer import TrainedModel, train_model
from imgtoletter.cli import app
from imgtoletter.domain.errors import ModelNotLoadedError

SMALL_GRID = {"svc__C": [10.0], "svc__gamma": ["scale"]}


@pytest.fixture(scope="module")
def trained() -> TrainedModel:
    features, labels = load_digits_dataset()
    return train_model(features, labels, param_grid=SMALL_GRID, cv=2)


def test_dataset_shape() -> None:
    features, labels = load_digits_dataset()
    assert features.shape == (1797, 64)
    assert set(labels) == set("0123456789")
    assert features.max() == 16


def test_training_meets_quality_target(trained: TrainedModel) -> None:
    assert trained.info.accuracy >= 0.97
    assert trained.info.macro_f1 >= 0.97
    assert trained.info.classes == tuple("0123456789")
    assert trained.info.mode == "digits"
    assert trained.info.n_features == 64


def test_classifier_probabilities(trained: TrainedModel) -> None:
    features, _ = load_digits_dataset()
    clf = SklearnClassifier(trained.pipeline, trained.info)
    proba = clf.predict_proba(features[:5])
    assert proba.shape == (5, 10)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0)
    single = clf.predict_proba(features[0])
    assert single.shape == (1, 10)
    assert clf.info is trained.info


def test_save_load_roundtrip(trained: TrainedModel, tmp_path: Path) -> None:
    path = tmp_path / "m" / "model.joblib"
    save_model(trained.pipeline, trained.info, path)
    pipeline, info = load_model(path)
    assert info == trained.info
    features, _ = load_digits_dataset()
    np.testing.assert_allclose(
        pipeline.predict_proba(features[:3]), trained.pipeline.predict_proba(features[:3])
    )


def test_missing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(ModelNotLoadedError):
        load_model(tmp_path / "nope.joblib")


def test_tampered_model_rejected(trained: TrainedModel, tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    save_model(trained.pipeline, trained.info, path)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ModelNotLoadedError, match="checksum"):
        load_model(path)


def test_invalid_metadata_rejected(trained: TrainedModel, tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    save_model(trained.pipeline, trained.info, path)
    path.with_suffix(".json").write_text("{}", encoding="utf-8")
    with pytest.raises(ModelNotLoadedError, match="metadata"):
        load_model(path)


def test_sklearn_version_mismatch_rejected(trained: TrainedModel, tmp_path: Path) -> None:
    path = tmp_path / "model.joblib"
    save_model(trained.pipeline, trained.info, path)
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["info"]["sklearn_version"] = "0.1.0"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ModelNotLoadedError, match="scikit-learn"):
        load_model(path)


def test_cli_train_writes_artifacts(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app, ["train", "digits", "--output-dir", str(tmp_path), "--cv", "2"]
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "digits.joblib").is_file()
    assert (tmp_path / "digits.json").is_file()
