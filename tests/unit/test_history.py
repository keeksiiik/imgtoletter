import io
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
from PIL import Image, ImageDraw

from imgtoletter.adapters.persistence.repository import SqlAlchemyHistoryRepository
from imgtoletter.adapters.persistence.session import create_engine_and_factory
from imgtoletter.api.app import create_app
from imgtoletter.config import Settings
from imgtoletter.domain.errors import HistoryUnavailableError
from tests.conftest import StubClassifier, make_prediction


async def test_add_list_count_newest_first(history_repo: SqlAlchemyHistoryRepository) -> None:
    for label in ("1", "2", "3"):
        await history_repo.add(make_prediction(label=label))
    records = await history_repo.list(limit=2, offset=0)
    assert [r.prediction.label for r in records] == ["3", "2"]
    assert await history_repo.count() == 3
    older = await history_repo.list(limit=2, offset=2)
    assert [r.prediction.label for r in older] == ["1"]
    assert [c.label for c in older[0].prediction.candidates] == ["1", "0", "1"]


async def test_storage_failure_is_wrapped(tmp_path: Path) -> None:
    engine, factory = create_engine_and_factory(
        f"sqlite+aiosqlite:///{tmp_path / 'missing' / 'x.db'}"
    )
    repo = SqlAlchemyHistoryRepository(factory)
    with pytest.raises(HistoryUnavailableError):
        await repo.add(make_prediction())
    with pytest.raises(HistoryUnavailableError):
        await repo.list(10, 0)
    with pytest.raises(HistoryUnavailableError):
        await repo.count()
    await engine.dispose()


def _png() -> bytes:
    img = Image.new("RGB", (60, 60), "white")
    ImageDraw.Draw(img).line((15, 10, 40, 50), fill="black", width=6)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
async def client(
    history_repo: SqlAlchemyHistoryRepository, tmp_path: Path
) -> AsyncIterator[httpx.AsyncClient]:
    app = create_app(Settings(model_dir=tmp_path / "none"), StubClassifier(), history_repo)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c,
    ):
        yield c


async def test_predict_is_recorded_and_listed(client: httpx.AsyncClient) -> None:
    for _ in range(3):
        r = await client.post("/api/v1/predict", files={"file": ("d.png", _png(), "image/png")})
        assert r.status_code == 200
    page = (await client.get("/api/v1/history", params={"limit": 2})).json()
    assert page["total"] == 3
    assert len(page["items"]) == 2
    assert page["items"][0]["label"] == "7"
    assert page["items"][0]["model_version"] == "test-1"
    assert len(page["items"][0]["image_sha256"]) == 64


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 101}, {"offset": -1}])
async def test_history_validates_paging(client: httpx.AsyncClient, params: dict[str, int]) -> None:
    assert (await client.get("/api/v1/history", params=params)).status_code == 422


async def test_history_disabled_returns_503(tmp_path: Path) -> None:
    app = create_app(Settings(model_dir=tmp_path / "none"), StubClassifier())
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c,
    ):
        assert (await c.get("/api/v1/history")).status_code == 503
        r = await c.post("/api/v1/predict", files={"file": ("d.png", _png(), "image/png")})
        assert r.status_code == 200


async def test_predict_survives_history_failure(tmp_path: Path) -> None:
    engine, factory = create_engine_and_factory(
        f"sqlite+aiosqlite:///{tmp_path / 'missing' / 'x.db'}"
    )
    app = create_app(
        Settings(model_dir=tmp_path / "none"),
        StubClassifier(),
        SqlAlchemyHistoryRepository(factory),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c,
    ):
        r = await c.post("/api/v1/predict", files={"file": ("d.png", _png(), "image/png")})
        assert r.status_code == 200
        assert (await c.get("/api/v1/history")).status_code == 503
    await engine.dispose()


@pytest.mark.parametrize(
    "url",
    [
        "postgresql+asyncpg://u:p@127.0.0.1:1/x",  # connection refused
        "postgresql+asyncpg://u:p@host.invalid:5432/x",  # unknown host
    ],
)
async def test_predict_survives_unreachable_postgres(url: str, tmp_path: Path) -> None:
    engine, factory = create_engine_and_factory(url)
    repo = SqlAlchemyHistoryRepository(factory)
    with pytest.raises(HistoryUnavailableError):
        await repo.count()
    app = create_app(Settings(model_dir=tmp_path / "none"), StubClassifier(), repo)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c,
    ):
        r = await c.post("/api/v1/predict", files={"file": ("d.png", _png(), "image/png")})
        assert r.status_code == 200
        history = await c.get("/api/v1/history")
        assert history.status_code == 503
        assert history.headers["content-type"].startswith("application/problem+json")
    await engine.dispose()


async def test_ready_reports_database_state(client: httpx.AsyncClient, tmp_path: Path) -> None:
    assert (await client.get("/health/ready")).json() == {"status": "ok"}
    _, factory = create_engine_and_factory(f"sqlite+aiosqlite:///{tmp_path / 'no' / 'x.db'}")
    app = create_app(
        Settings(model_dir=tmp_path / "none"),
        StubClassifier(),
        SqlAlchemyHistoryRepository(factory),
    )
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as broken,
    ):
        response = await broken.get("/health/ready")
    assert response.status_code == 503
    assert response.json() == {"status": "database unavailable"}
