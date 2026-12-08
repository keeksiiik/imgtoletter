"""Command-line interface."""

import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import typer

from imgtoletter.adapters.ml.datasets import (
    download_comnist,
    load_digits_dataset,
    load_letters_dataset,
)
from imgtoletter.adapters.ml.model_store import model_path_for, save_model
from imgtoletter.adapters.ml.trainer import train_model
from imgtoletter.config import Settings
from imgtoletter.domain.modes import DIGITS, LETTERS, RecognitionMode
from imgtoletter.logging import configure_logging

app = typer.Typer(help="imgtoletter command-line tools")
logger = logging.getLogger(__name__)


class TrainTarget(StrEnum):
    """What ``train`` should train."""

    DIGITS = "digits"
    LETTERS = "letters"
    ALL = "all"


@app.callback()
def main() -> None:
    """imgtoletter CLI."""


def _train_one(
    mode: RecognitionMode,
    output_dir: Path,
    archive: Path | None,
    cv: int,
    seed: int,
    data_dir: Path,
) -> None:
    if mode is DIGITS:
        features, labels = load_digits_dataset()
    else:
        zip_path = archive or data_dir / "Cyrillic.zip"
        if not zip_path.is_file():
            download_comnist(zip_path)
        features, labels = load_letters_dataset(zip_path)
    result = train_model(features, labels, mode=mode, cv=cv, seed=seed)
    save_model(result.pipeline, result.info, model_path_for(output_dir, mode.name))
    logger.info(
        "model %s: accuracy=%.4f macro_f1=%.4f",
        result.info.version,
        result.info.accuracy,
        result.info.macro_f1,
    )


@app.command()
def train(
    target: Annotated[
        TrainTarget, typer.Argument(help="digits, letters or all")
    ] = TrainTarget.DIGITS,
    output_dir: Annotated[Path | None, typer.Option(help="Directory for model artifacts")] = None,
    data: Annotated[
        Path | None, typer.Option(help="Local CoMNIST Cyrillic.zip (downloaded if omitted)")
    ] = None,
    cv: Annotated[int, typer.Option(help="Cross-validation folds")] = 5,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
) -> None:
    """Train classifiers and save them as ``<output-dir>/<mode>.joblib``."""
    settings = Settings()
    configure_logging(settings.log_level)
    modes = {
        TrainTarget.DIGITS: [DIGITS],
        TrainTarget.LETTERS: [LETTERS],
        TrainTarget.ALL: [DIGITS, LETTERS],
    }[target]
    for mode in modes:
        _train_one(mode, output_dir or settings.model_dir, data, cv, seed, settings.data_dir)
