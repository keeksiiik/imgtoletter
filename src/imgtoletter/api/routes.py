"""Prediction and model endpoints."""

import base64
import binascii
from typing import Annotated

from fastapi import APIRouter, File, Query, UploadFile

from imgtoletter.api.deps import HistoryDep, ModelInfoDep, PredictDep, SettingsDep
from imgtoletter.api.schemas import (
    CandidateOut,
    CanvasIn,
    HistoryItemOut,
    HistoryPage,
    ModelInfoOut,
    PredictionOut,
)
from imgtoletter.domain.errors import ImageTooLargeError, InvalidImageError
from imgtoletter.domain.models import Prediction

router = APIRouter(prefix="/api/v1", tags=["recognition"])


def _out(prediction: Prediction) -> PredictionOut:
    return PredictionOut(
        label=prediction.label,
        confidence=prediction.confidence,
        candidates=[
            CandidateOut(label=c.label, probability=c.probability) for c in prediction.candidates
        ],
        probabilities={c.label: c.probability for c in prediction.probabilities},
        uncertain=prediction.uncertain,
        model_version=prediction.model_version,
    )


def decode_data_url(data_url: str, max_bytes: int) -> bytes:
    """Decode a ``data:image/...;base64,`` URL into bytes.

    Raises:
        InvalidImageError: If the URL is malformed.
        ImageTooLargeError: If the decoded payload exceeds ``max_bytes``.
    """
    header, sep, payload = data_url.partition(",")
    if not sep or not header.startswith("data:image/") or not header.endswith(";base64"):
        raise InvalidImageError("expected a base64 image data URL")
    if len(payload) > max_bytes * 4 // 3 + 4:
        raise ImageTooLargeError(f"payload larger than {max_bytes} bytes")
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise InvalidImageError("invalid base64 payload") from exc


@router.post("/predict")
async def predict(
    use_case: PredictDep, settings: SettingsDep, file: Annotated[UploadFile, File()]
) -> PredictionOut:
    """Recognise a handwritten character in an uploaded PNG/JPEG/HEIC file."""
    raw = await file.read(settings.max_upload_bytes + 1)
    return _out(await use_case.execute(raw))


@router.post("/predict/canvas")
async def predict_canvas(
    body: CanvasIn, use_case: PredictDep, settings: SettingsDep
) -> PredictionOut:
    """Recognise a handwritten character drawn on a browser canvas."""
    raw = decode_data_url(body.image, settings.max_upload_bytes)
    return _out(await use_case.execute(raw))


@router.get("/model")
async def model(info: ModelInfoDep) -> ModelInfoOut:
    """Return metadata of the active model."""
    return ModelInfoOut(
        version=info.version,
        dataset=info.dataset,
        trained_at=info.trained_at,
        accuracy=info.accuracy,
        macro_f1=info.macro_f1,
        n_features=info.n_features,
        classes=list(info.classes),
    )


@router.get("/history")
async def history(
    repo: HistoryDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HistoryPage:
    """Return past predictions, newest first."""
    records = await repo.list(limit, offset)
    return HistoryPage(
        items=[
            HistoryItemOut(
                id=r.id,
                created_at=r.created_at,
                label=r.prediction.label,
                confidence=r.prediction.confidence,
                uncertain=r.prediction.uncertain,
                image_sha256=r.prediction.image_sha256,
                model_version=r.prediction.model_version,
            )
            for r in records
        ],
        total=await repo.count(),
        limit=limit,
        offset=offset,
    )
