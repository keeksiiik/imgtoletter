"""Health-check endpoints."""

from fastapi import APIRouter, Request, Response

router = APIRouter(prefix="/health", tags=["health"])


@router.get("/live")
async def live() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/ready")
async def ready(request: Request, response: Response) -> dict[str, str]:
    """Readiness probe: ready once at least one model is loaded."""
    if not request.app.state.model_infos:
        response.status_code = 503
        return {"status": "model not loaded"}
    return {"status": "ok", "modes": ",".join(sorted(request.app.state.model_infos))}
