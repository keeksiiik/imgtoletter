"""Persistence of trained models with integrity checking."""

import hashlib
import json
import logging
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from imgtoletter.domain.errors import ModelNotLoadedError
from imgtoletter.domain.models import ModelInfo

logger = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_path_for(model_dir: Path, name: str) -> Path:
    """Return the path of a named model artifact inside the model directory."""
    return model_dir / f"{name}.joblib"


def _metadata_path(model_path: Path) -> Path:
    return model_path.with_suffix(".json")


def _minor(version: str) -> str:
    return ".".join(version.split(".")[:2])


def save_model(pipeline: Pipeline, info: ModelInfo, model_path: Path) -> None:
    """Write the model (joblib) and its metadata (JSON, including SHA-256).

    Args:
        pipeline: Fitted sklearn pipeline.
        info: Model metadata.
        model_path: Destination of the joblib file; metadata goes next to it.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    payload: dict[str, Any] = {"sha256": _sha256(model_path), "info": asdict(info)}
    payload["info"]["trained_at"] = info.trained_at.isoformat()
    _metadata_path(model_path).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    logger.info("saved model %s to %s", info.version, model_path)


def load_model(model_path: Path) -> tuple[Pipeline, ModelInfo]:
    """Load a model after verifying its checksum and sklearn version.

    Only load artifacts from a trusted location: joblib uses pickle internally, so the
    SHA-256 check protects against corruption and tampering with the file alone, not
    against a tampered metadata file.

    Args:
        model_path: Path of the joblib file.

    Returns:
        The pipeline and its metadata.

    Raises:
        ModelNotLoadedError: If files are missing, corrupted, or incompatible.
    """
    meta_path = _metadata_path(model_path)
    if not model_path.is_file() or not meta_path.is_file():
        raise ModelNotLoadedError(f"model artifacts not found at {model_path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        raw = dict(meta["info"])
        raw["trained_at"] = datetime.fromisoformat(raw["trained_at"])
        raw["classes"] = tuple(raw["classes"])
        info = ModelInfo(**raw)
        expected = str(meta["sha256"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ModelNotLoadedError("model metadata is invalid") from exc
    if _sha256(model_path) != expected:
        raise ModelNotLoadedError("model checksum mismatch")
    if _minor(info.sklearn_version) != _minor(sklearn.__version__):
        raise ModelNotLoadedError(
            f"model trained with scikit-learn {info.sklearn_version}, "
            f"runtime has {sklearn.__version__}"
        )
    pipeline: Pipeline = joblib.load(model_path)
    return pipeline, info
