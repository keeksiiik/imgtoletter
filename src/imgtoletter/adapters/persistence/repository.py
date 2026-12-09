"""SQLAlchemy implementation of the history repository."""

import logging
from collections.abc import Sequence
from typing import override

from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from imgtoletter.adapters.persistence.models import PredictionRow
from imgtoletter.domain.errors import HistoryUnavailableError
from imgtoletter.domain.models import Candidate, HistoryRecord, Prediction
from imgtoletter.domain.ports import HistoryRepository

logger = logging.getLogger(__name__)

# Driver-level failures (connection refused, unknown host, connect timeout) reach us as
# OSError, not SQLAlchemyError: asyncpg raises them before SQLAlchemy can wrap them.
_STORAGE_ERRORS = (SQLAlchemyError, OSError)


def _to_record(row: PredictionRow) -> HistoryRecord:
    return HistoryRecord(
        id=row.id,
        created_at=row.created_at,
        prediction=Prediction(
            label=row.label,
            confidence=row.confidence,
            candidates=tuple(
                Candidate(str(c["label"]), float(c["probability"]))
                for c in row.candidates
                if isinstance(c, dict)  # rows written before migration 0002 hold bare floats
            ),
            uncertain=row.uncertain,
            model_version=row.model_version,
            image_sha256=row.image_sha256,
        ),
    )


class SqlAlchemyHistoryRepository(HistoryRepository):
    """Stores predictions in a relational database."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        """Create the repository.

        Args:
            session_factory: Factory of async sessions.
        """
        self._session_factory = session_factory

    @override
    async def add(self, prediction: Prediction) -> None:
        row = PredictionRow(
            label=prediction.label,
            confidence=prediction.confidence,
            uncertain=prediction.uncertain,
            image_sha256=prediction.image_sha256,
            model_version=prediction.model_version,
            candidates=[
                {"label": c.label, "probability": c.probability} for c in prediction.candidates
            ],
        )
        try:
            async with self._session_factory() as session, session.begin():
                session.add(row)
        except _STORAGE_ERRORS as exc:
            logger.exception("failed to store prediction")
            raise HistoryUnavailableError("history storage failed") from exc

    @override
    async def list(self, limit: int, offset: int) -> Sequence[HistoryRecord]:
        stmt = (
            select(PredictionRow)
            .order_by(PredictionRow.created_at.desc(), PredictionRow.id.desc())
            .limit(limit)
            .offset(offset)
        )
        try:
            async with self._session_factory() as session:
                rows = (await session.scalars(stmt)).all()
        except _STORAGE_ERRORS as exc:
            logger.exception("failed to read history")
            raise HistoryUnavailableError("history storage failed") from exc
        return [_to_record(row) for row in rows]

    @override
    async def count(self) -> int:
        try:
            async with self._session_factory() as session:
                return int(
                    await session.scalar(select(func.count()).select_from(PredictionRow)) or 0
                )
        except _STORAGE_ERRORS as exc:
            logger.exception("failed to count history")
            raise HistoryUnavailableError("history storage failed") from exc
