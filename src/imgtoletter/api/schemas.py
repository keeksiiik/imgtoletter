"""Pydantic request/response schemas."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field


class CandidateOut(BaseModel):
    """One possible class."""

    label: str
    probability: float = Field(ge=0, le=1)


class PredictionOut(BaseModel):
    """Prediction response."""

    label: str
    confidence: float = Field(ge=0, le=1)
    candidates: list[CandidateOut]
    uncertain: bool
    mode: str
    model_version: str


class CanvasIn(BaseModel):
    """Canvas upload as a base64 data URL."""

    image: str = Field(min_length=1)


class ModelInfoOut(BaseModel):
    """Model metadata response."""

    version: str
    mode: str
    dataset: str
    trained_at: datetime
    accuracy: float
    macro_f1: float
    n_features: int
    classes: list[str]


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
    mode: str
    label: str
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


class ModeOut(BaseModel):
    """Availability of a recognition mode."""

    name: str
    title: str
    loaded: bool
