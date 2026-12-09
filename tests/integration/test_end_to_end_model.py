"""Full pipeline with a really trained model (no external services needed)."""

import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from numpy.typing import NDArray
from PIL import Image

from imgtoletter.adapters.ml.charset import load_charset
from imgtoletter.adapters.ml.model_store import model_path_for, save_model
from imgtoletter.adapters.ml.trainer import train_model
from imgtoletter.api.app import create_app
from imgtoletter.config import Settings
from imgtoletter.domain.model_spec import IMAGE_SIDE, MODEL_NAME

CHARSET = Path(__file__).resolve().parents[2] / "data" / "charset.npz"


def _subset() -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Every 8th sample of the bundled character set: all 53 classes, trains in seconds."""
    features, labels = load_charset(CHARSET)
    return features[::8], labels[::8]


def _png(sample: NDArray[np.float64]) -> bytes:
    """Render a 16x16 sample (bright strokes on black) as a larger PNG."""
    img = Image.fromarray(sample.reshape(IMAGE_SIDE, IMAGE_SIDE).astype(np.uint8))
    buf = io.BytesIO()
    img.resize((128, 128), Image.Resampling.NEAREST).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    features, labels = _subset()
    result = train_model(
        features, labels, param_grid={"svc__C": [10.0], "svc__gamma": ["scale"]}, cv=2
    )
    model_dir = tmp_path_factory.mktemp("model")
    save_model(result.pipeline, result.info, model_path_for(model_dir, MODEL_NAME))
    with TestClient(create_app(Settings(model_dir=model_dir))) as c:
        yield c


def test_rendered_training_samples_are_recognised(client: TestClient) -> None:
    features, labels = _subset()
    picks = range(0, len(labels), len(labels) // 60)
    correct = 0
    for i in picks:
        response = client.post(
            "/api/v1/predict", files={"file": ("c.png", _png(features[i]), "image/png")}
        )
        assert response.status_code == 200
        correct += response.json()["label"] == labels[i]
    assert correct / len(picks) >= 0.8


def test_model_endpoint_reports_all_classes(client: TestClient) -> None:
    body = client.get("/api/v1/model").json()
    assert len(body["classes"]) == 53
    assert body["n_features"] == IMAGE_SIDE**2
