"""Repository and migrations against a real PostgreSQL (testcontainers, needs Docker)."""

from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from testcontainers.postgres import PostgresContainer

from imgtoletter.adapters.persistence.repository import SqlAlchemyHistoryRepository
from imgtoletter.adapters.persistence.session import create_engine_and_factory
from tests.conftest import make_prediction

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pg_url() -> Iterator[str]:
    try:
        container = PostgresContainer("postgres:16-alpine", driver="asyncpg")
        container.start()
    except Exception as exc:
        pytest.skip(f"Docker is not available: {exc}")
    try:
        yield container.get_connection_url()
    finally:
        container.stop()


@pytest.fixture(scope="module")
def migrated_url(pg_url: str) -> str:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", pg_url)
    command.upgrade(cfg, "head")
    return pg_url


async def test_migration_creates_table_and_downgrades(pg_url: str) -> None:
    cfg = Config("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", pg_url)
    engine, _ = create_engine_and_factory(pg_url)

    async def tables() -> set[str]:
        async with engine.connect() as conn:
            rows = await conn.execute(
                text("select tablename from pg_tables where schemaname = 'public'")
            )
            return {r[0] for r in rows}

    import asyncio

    await asyncio.to_thread(command.upgrade, cfg, "head")
    assert "predictions" in await tables()
    await asyncio.to_thread(command.downgrade, cfg, "base")
    assert "predictions" not in await tables()
    await engine.dispose()


async def test_repository_roundtrip_on_postgres(migrated_url: str) -> None:
    engine, factory = create_engine_and_factory(migrated_url)
    repo = SqlAlchemyHistoryRepository(factory)
    await repo.add(make_prediction(label="4"))
    await repo.add(make_prediction(label="Ж", mode="letters"))
    records = await repo.list(limit=10, offset=0)
    assert [r.prediction.label for r in records][:2] == ["Ж", "4"]
    assert await repo.count() >= 2
    assert records[0].created_at.tzinfo is not None
    await engine.dispose()
