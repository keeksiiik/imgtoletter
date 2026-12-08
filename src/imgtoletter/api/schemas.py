"""Pydantic request/response schemas."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class PredictionOut(BaseModel):
    """Prediction response."""

    label: int
    confidence: float = Field(ge=0, le=1)
    probabilities: list[float]
    uncertain: bool
    model_version: str


class CanvasIn(BaseModel):
    """Canvas upload as a base64 data URL."""

    image: str = Field(min_length=1)


class ModelInfoOut(BaseModel):
    """Model metadata response."""

    version: str
    dataset: str
    trained_at: datetime
    accuracy: float
    macro_f1: float
    n_features: int
    classes: list[int]


class Problem(BaseModel):
    """RFC 7807 problem details."""

    type: str = "about:blank"
    title: str
    status: int
    detail: str


class HistoryItemOut(BaseModel):
    """One stored prediction."""

    id: UUID
    created_at: datetime
    label: int
    confidence: float
    uncertain: bool
    image_sha256: str
    model_version: str


class HistoryPage(BaseModel):
    """Page of history items, newest first."""

    items: list[HistoryItemOut]
    total: int
    limit: int
    offset: int
