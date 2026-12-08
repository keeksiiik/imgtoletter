import base64
import io
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from imgtoletter.api.app import create_app
from imgtoletter.config import Settings
from tests.conftest import StubClassifier


def _stroke_png(fmt: str = "PNG") -> bytes:
    img = Image.new("RGB", (60, 60), "white")
    ImageDraw.Draw(img).line((15, 10, 40, 50), fill="black", width=6)
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _data_url(raw: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(raw).decode()


@pytest.fixture
def client(stub: StubClassifier, tmp_path: Path) -> Iterator[TestClient]:
    settings = Settings(model_dir=tmp_path / "none", max_upload_bytes=50_000)
    with TestClient(
        create_app(settings, {"all": stub, "letters": StubClassifier("Ж", 0.8, "letters")})
    ) as c:
        yield c


@pytest.fixture
def client_no_model(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(Settings(model_dir=tmp_path / "none"))) as c:
        yield c


def _upload(client: TestClient, data: bytes, name: str = "d.png") -> object:
    return client.post("/api/v1/predict", files={"file": (name, data, "image/png")})


def test_predict_upload(client: TestClient) -> None:
    response = _upload(client, _stroke_png())
    assert response.status_code == 200  # type: ignore[attr-defined]
    body = response.json()  # type: ignore[attr-defined]
    assert body["label"] == "7"
    assert body["model_version"] == "test-1"
    assert len(body["candidates"]) == 3
    assert body["candidates"][0] == {"label": "7", "probability": pytest.approx(0.9)}
    assert body["mode"] == "all"
    assert body["uncertain"] is False


def test_predict_canvas(client: TestClient) -> None:
    response = client.post("/api/v1/predict/canvas", json={"image": _data_url(_stroke_png())})
    assert response.status_code == 200
    assert response.json()["label"] == "7"


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (b"not an image", 422),
        (b"", 422),
        (_stroke_png("GIF"), 415),
        (b"\x00" * 60_000, 413),
    ],
)
def test_predict_rejects_bad_uploads(client: TestClient, payload: bytes, status: int) -> None:
    response = _upload(client, payload)
    assert response.status_code == status  # type: ignore[attr-defined]
    assert response.headers["content-type"].startswith("application/problem+json")  # type: ignore[attr-defined]


def test_blank_canvas_is_unprocessable(client: TestClient) -> None:
    buf = io.BytesIO()
    Image.new("RGB", (40, 40), "white").save(buf, format="PNG")
    response = client.post("/api/v1/predict/canvas", json={"image": _data_url(buf.getvalue())})
    assert response.status_code == 422
    assert response.json()["title"] == "Empty image"


@pytest.mark.parametrize(
    ("image", "status"),
    [
        ("hello", 422),
        ("data:text/plain;base64,aGVsbG8=", 422),
        ("data:image/png;base64,!!!notbase64!!!", 422),
        ("data:image/png;base64," + "A" * 100_000, 413),
    ],
)
def test_canvas_rejects_bad_data_urls(client: TestClient, image: str, status: int) -> None:
    assert client.post("/api/v1/predict/canvas", json={"image": image}).status_code == status


def test_missing_file_field_is_validation_error(client: TestClient) -> None:
    assert client.post("/api/v1/predict").status_code == 422


def test_model_endpoint(client: TestClient) -> None:
    body = client.get("/api/v1/model").json()
    assert body["version"] == "test-1"
    assert body["classes"] == list("0123456789")
    assert body["mode"] == "all"


def test_ready_and_live(client: TestClient) -> None:
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200


def test_without_model_service_degrades_to_503(client_no_model: TestClient) -> None:
    assert client_no_model.get("/health/live").status_code == 200
    assert client_no_model.get("/health/ready").status_code == 503
    assert client_no_model.get("/api/v1/model").status_code == 503
    assert _upload(client_no_model, _stroke_png()).status_code == 503  # type: ignore[attr-defined]


def test_index_page_served(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert '<canvas id="pad"' in response.text
    assert "/api/v1/predict/canvas" in response.text
    assert 'id="file"' in response.text  # photo upload


def test_letters_mode_prediction(client: TestClient) -> None:
    response = client.post(
        "/api/v1/predict?mode=letters", files={"file": ("d.png", _stroke_png(), "image/png")}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["label"] == "Ж"
    assert body["mode"] == "letters"
    assert body["uncertain"] is False


def test_canvas_letters_mode(client: TestClient) -> None:
    response = client.post(
        "/api/v1/predict/canvas?mode=letters", json={"image": _data_url(_stroke_png())}
    )
    assert response.status_code == 200
    assert response.json()["label"] == "Ж"


def test_unknown_mode_is_validation_error(client: TestClient) -> None:
    response = client.post(
        "/api/v1/predict?mode=hieroglyphs", files={"file": ("d.png", _stroke_png(), "image/png")}
    )
    assert response.status_code == 422


def test_modes_endpoint_and_model_per_mode(client: TestClient) -> None:
    modes = {m["name"]: m for m in client.get("/api/v1/modes").json()}
    assert modes["all"]["loaded"]
    assert modes["letters"]["loaded"]
    letters = client.get("/api/v1/model", params={"mode": "letters"}).json()
    assert letters["mode"] == "letters"
    assert letters["classes"][0] == "А"


def test_only_loaded_modes_are_served(stub: StubClassifier, tmp_path: Path) -> None:
    settings = Settings(model_dir=tmp_path / "none")
    with TestClient(create_app(settings, {"all": stub})) as c:
        modes = {m["name"]: m["loaded"] for m in c.get("/api/v1/modes").json()}
        assert modes == {"all": True, "digits": False, "letters": False}
        assert c.get("/health/ready").json()["modes"] == "all"
        r = c.post(
            "/api/v1/predict?mode=letters", files={"file": ("d.png", _stroke_png(), "image/png")}
        )
        assert r.status_code == 503
        assert "letters" in r.json()["detail"]
