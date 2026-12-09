"""Command-line interface."""

import logging
from pathlib import Path
from typing import Annotated

import typer

from imgtoletter.adapters.ml.charset import build_charset, load_charset, save_charset
from imgtoletter.adapters.ml.datasets import download_comnist
from imgtoletter.adapters.ml.model_store import model_path_for, save_model
from imgtoletter.adapters.ml.trainer import train_model
from imgtoletter.config import Settings
from imgtoletter.domain.model_spec import MODEL_NAME
from imgtoletter.logging import configure_logging

app = typer.Typer(help="imgtoletter command-line tools")
logger = logging.getLogger(__name__)


@app.callback()
def main() -> None:
    """imgtoletter CLI."""


@app.command()
def train(
    output_dir: Annotated[Path | None, typer.Option(help="Directory for model artifacts")] = None,
    data: Annotated[
        Path | None, typer.Option(help="Training data (default: <data-dir>/charset.npz)")
    ] = None,
    cv: Annotated[int, typer.Option(help="Cross-validation folds")] = 3,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
    if_missing: Annotated[
        bool, typer.Option("--if-missing", help="Skip training if the model file already exists")
    ] = False,
) -> None:
    """Train the classifier (digits + Russian letters) and save it as ``all.joblib``."""
    settings = Settings()
    configure_logging(settings.log_level)
    model_path = model_path_for(output_dir or settings.model_dir, MODEL_NAME)
    if if_missing and model_path.is_file():
        logger.info("model %s already exists, skipping training", model_path)
        return
    features, labels = load_charset(data or settings.data_dir / "charset.npz")
    result = train_model(features, labels, cv=cv, seed=seed)
    save_model(result.pipeline, result.info, model_path)
    logger.info(
        "model %s: accuracy=%.4f macro_f1=%.4f",
        result.info.version,
        result.info.accuracy,
        result.info.macro_f1,
    )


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
