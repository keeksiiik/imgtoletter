"""Async engine and session factory."""

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

# A database that does not answer must not stall predictions for asyncpg's default 60 s.
CONNECT_TIMEOUT_SECONDS = 3.0


def create_engine_and_factory(url: str) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create an async engine and its session factory.

    Args:
        url: SQLAlchemy async database URL.

    Returns:
        The engine (to be disposed on shutdown) and a session factory.
    """
    connect_args = {"timeout": CONNECT_TIMEOUT_SECONDS} if "+asyncpg" in url else {}
    engine = create_async_engine(url, pool_pre_ping=True, connect_args=connect_args)
    return engine, async_sessionmaker(engine, expire_on_commit=False)
