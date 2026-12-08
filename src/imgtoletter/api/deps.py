"""FastAPI dependencies."""

from typing import Annotated

from fastapi import Depends, Request

from imgtoletter.application.predict import PredictUseCase
from imgtoletter.config import Settings
from imgtoletter.domain.errors import HistoryUnavailableError, ModelNotLoadedError
from imgtoletter.domain.models import ModelInfo
from imgtoletter.domain.ports import HistoryRepository


def get_settings(request: Request) -> Settings:
    """Return application settings."""
    settings: Settings = request.app.state.settings
    return settings


def get_predict_use_case(request: Request) -> PredictUseCase:
    """Return the predict use case or fail if no model is loaded."""
    use_case: PredictUseCase | None = request.app.state.predict_use_case
    if use_case is None:
        raise ModelNotLoadedError("no trained model loaded; run `imgtoletter train`")
    return use_case


def get_model_info(request: Request) -> ModelInfo:
    """Return the active model metadata or fail if no model is loaded."""
    info: ModelInfo | None = request.app.state.model_info
    if info is None:
        raise ModelNotLoadedError("no trained model loaded; run `imgtoletter train`")
    return info


def get_history(request: Request) -> HistoryRepository:
    """Return the history repository or fail if history is disabled."""
    history: HistoryRepository | None = request.app.state.history
    if history is None:
        raise HistoryUnavailableError("history is disabled")
    return history


HistoryDep = Annotated[HistoryRepository, Depends(get_history)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
PredictDep = Annotated[PredictUseCase, Depends(get_predict_use_case)]
ModelInfoDep = Annotated[ModelInfo, Depends(get_model_info)]
