"""Full pipeline with a really trained model (no external services needed)."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from imgtoletter.adapters.ml.datasets import load_digits_dataset
from imgtoletter.adapters.ml.model_store import model_path_for, save_model
from imgtoletter.adapters.ml.trainer import train_model
from imgtoletter.api.app import create_app
from imgtoletter.config import Settings
from tests.conftest import digit_png


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    features, labels = load_digits_dataset()
    result = train_model(
        features, labels, param_grid={"svc__C": [10.0], "svc__gamma": ["scale"]}, cv=2
    )
    model_dir = tmp_path_factory.mktemp("model")
    save_model(result.pipeline, result.info, model_path_for(model_dir, "digits"))
    with TestClient(create_app(Settings(model_dir=model_dir))) as c:
        yield c


def test_rendered_digits_are_recognised(client: TestClient) -> None:
    features, labels = load_digits_dataset()
    correct = 0
    total = 60
    for sample, label in zip(features[:total], labels[:total], strict=True):
        response = client.post(
            "/api/v1/predict?mode=digits", files={"file": ("d.png", digit_png(sample), "image/png")}
        )
        assert response.status_code == 200
        correct += response.json()["label"] == label
    assert correct / total >= 0.9
