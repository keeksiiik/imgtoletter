"""Browser UI (single static page with a drawing canvas)."""

from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter()

_INDEX = Path(__file__).resolve().parent.parent / "static" / "index.html"


@router.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the canvas page."""
    return FileResponse(_INDEX, media_type="text/html")
