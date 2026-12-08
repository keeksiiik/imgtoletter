"""Command-line interface."""

import logging
from pathlib import Path
from typing import Annotated

import typer

from imgtoletter.adapters.ml.datasets import load_digits_dataset
from imgtoletter.adapters.ml.model_store import save_model
from imgtoletter.adapters.ml.trainer import train_model
from imgtoletter.config import Settings
from imgtoletter.logging import configure_logging

app = typer.Typer(help="imgtoletter command-line tools")
logger = logging.getLogger(__name__)


@app.callback()
def main() -> None:
    """imgtoletter CLI."""


@app.command()
def train(
    output: Annotated[Path | None, typer.Option(help="Where to save model.joblib")] = None,
    cv: Annotated[int, typer.Option(help="Cross-validation folds")] = 5,
    seed: Annotated[int, typer.Option(help="Random seed")] = 42,
) -> None:
    """Train the digit classifier on sklearn digits and save the artifact."""
    settings = Settings()
    configure_logging(settings.log_level)
    features, labels = load_digits_dataset()
    result = train_model(features, labels, cv=cv, seed=seed)
    target = output or settings.model_path
    save_model(result.pipeline, result.info, target)
    logger.info(
        "model %s: accuracy=%.4f macro_f1=%.4f",
        result.info.version,
        result.info.accuracy,
        result.info.macro_f1,
    )
