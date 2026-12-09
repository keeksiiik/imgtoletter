"""Health-check endpoints."""

from fastapi import APIRouter, Request, Response

from imgtoletter.domain.errors import HistoryUnavailableError
from imgtoletter.domain.ports import HistoryRepository

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def live() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request, response: Response) -> dict[str, str]:
    """Readiness probe: the model is loaded and, if history is enabled, the database answers."""
    if request.app.state.model_info is None:
        response.status_code = 503
        return {"status": "model not loaded"}
    history: HistoryRepository | None = request.app.state.history
    if history is not None:
        try:
            await history.count()
        except HistoryUnavailableError:
            response.status_code = 503
            return {"status": "database unavailable"}
    return {"status": "ok"}
