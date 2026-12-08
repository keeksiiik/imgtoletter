"""Command-line interface."""

import logging
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from numpy.typing import NDArray

from imgtoletter.adapters.ml.charset import build_charset, load_charset, save_charset
from imgtoletter.adapters.ml.datasets import (
    download_comnist,
    load_digits_dataset,
    load_letters_dataset,
)
from imgtoletter.adapters.ml.model_store import model_path_for, save_model
from imgtoletter.adapters.ml.trainer import train_model
from imgtoletter.config import Settings
from imgtoletter.domain.modes import ALL, DIGITS, LETTERS, RecognitionMode
from imgtoletter.logging import configure_logging

app = typer.Typer(help="imgtoletter command-line tools")
logger = logging.getLogger(__name__)


class TrainTarget(StrEnum):
    """What ``train`` should train."""

    ALL = "all"
    DIGITS = "digits"
    LETTERS = "letters"
    EVERYTHING = "everything"


@app.callback()
def main() -> None:
    """imgtoletter CLI."""


def _load_training_data(
    mode: RecognitionMode, data: Path | None, data_dir: Path
) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    if mode is ALL:
        return load_charset(data or data_dir / "charset.npz")
    if mode is DIGITS:
        return load_digits_dataset()
    zip_path = data or data_dir / "Cyrillic.zip"
    if not zip_path.is_file():
        download_comnist(zip_path)
    return load_letters_dataset(zip_path)


def _train_one(
    mode: RecognitionMode, output_dir: Path, data: Path | None, cv: int, seed: int, data_dir: Path
) -> None:
    features, labels = _load_training_data(mode, data, data_dir)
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
        TrainTarget, typer.Argument(help="all (digits+letters, default), digits, letters")
    ] = TrainTarget.ALL,
    output_dir: Annotated[Path | None, typer.Option(help="Directory for model artifacts")] = None,
    data: Annotated[
        Path | None,
        typer.Option(help="Training data: charset.npz for 'all', Cyrillic.zip for 'letters'"),
    ] = None,
    cv: Annotated[int, typer.Option(help="Cross-validation folds")] = 3,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    if_missing: Annotated[
        bool, typer.Option("--if-missing", help="Skip modes whose model file already exists")
    ] = False,
) -> None:
    """Train a classifier and save it as ``<output-dir>/<mode>.joblib``."""
    settings = Settings()
    configure_logging(settings.log_level)
    modes = {
        TrainTarget.ALL: [ALL],
        TrainTarget.DIGITS: [DIGITS],
        TrainTarget.LETTERS: [LETTERS],
        TrainTarget.EVERYTHING: [ALL, DIGITS, LETTERS],
    }[target]
    target_dir = output_dir or settings.model_dir
    for mode in modes:
        if if_missing and model_path_for(target_dir, mode.name).is_file():
            logger.info("model for mode %s already exists, skipping training", mode.name)
            continue
        _train_one(mode, target_dir, data, cv, seed, settings.data_dir)


@app.command("build-dataset")
def build_dataset(
    cmnist_dir: Annotated[
        Path, typer.Option(help="Local clone of github.com/bolattleubayev/cmnist")
    ],
    comnist_zip: Annotated[
        Path | None, typer.Option(help="CoMNIST Cyrillic.zip (downloaded if omitted)")
    ] = None,
    output: Annotated[Path | None, typer.Option(help="Output .npz file")] = None,
    mnist_dir: Annotated[
        Path | None, typer.Option(help="Extracted MNIST PNG tree (default: sklearn digits)")
    ] = None,
    per_class: Annotated[int, typer.Option(help="Max samples per source class")] = 200,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
) -> None:
    """Build the unified character set (digits + Cyrillic letters) as one .npz file."""
    settings = Settings()
    configure_logging(settings.log_level)
    archive = comnist_zip or settings.data_dir / "Cyrillic.zip"
    if not archive.is_file():
        download_comnist(archive)
    charset = build_charset(
        cmnist_dir, archive, per_class=per_class, seed=seed, mnist_dir=mnist_dir
    )
    target = output or settings.data_dir / "charset.npz"
    save_charset(charset, target)
    logger.info("saved %d samples to %s", len(charset.labels), target)
