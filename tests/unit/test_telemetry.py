import io
from pathlib import Path

from fastapi.testclient import TestClient
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from PIL import Image, ImageDraw

from imgtoletter.api.app import create_app
from imgtoletter.config import Settings
from tests.conftest import StubClassifier


def _png() -> bytes:
    img = Image.new("RGB", (60, 60), "white")
    ImageDraw.Draw(img).line((15, 10, 40, 50), fill="black", width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_predict_emits_request_and_predict_spans(tmp_path: Path) -> None:
    exporter = InMemorySpanExporter()
    app = create_app(
        Settings(model_dir=tmp_path / "none"), {"digits": StubClassifier()}, span_exporter=exporter
    )
    with TestClient(app) as client:
        response = client.post("/api/v1/predict", files={"file": ("d.png", _png(), "image/png")})
        assert response.status_code == 200
    spans = {s.name: s for s in exporter.get_finished_spans()}
    predict = spans["predict"]
    assert predict.attributes is not None
    assert predict.attributes["prediction.label"] == "7"
    assert any("/api/v1/predict" in name for name in spans)


def test_tracing_disabled_by_default(tmp_path: Path) -> None:
    app = create_app(Settings(model_dir=tmp_path / "none"), {"digits": StubClassifier()})
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200


def test_tracing_enabled_by_setting(tmp_path: Path) -> None:
    app = create_app(
        Settings(model_dir=tmp_path / "none", otel_enabled=True), {"digits": StubClassifier()}
    )
    with TestClient(app) as client:
        assert client.get("/health/live").status_code == 200
