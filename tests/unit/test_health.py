import pytest
from fastapi.testclient import TestClient

from imgtoletter.api.app import create_app
from imgtoletter.config import Settings


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(Settings()))


def test_live_returns_ok(client: TestClient) -> None:
    response = client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_settings_defaults() -> None:
    settings = Settings()
    assert settings.max_upload_bytes == 10_485_760
    assert 0 < settings.confidence_threshold < 1
