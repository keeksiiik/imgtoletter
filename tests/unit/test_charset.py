import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from imgtoletter.adapters.ml.charset import (
    build_charset,
    class_label,
    cmnist_class,
    load_charset,
    save_charset,
)
from imgtoletter.cli import app
from tests.unit.test_letters_dataset import _make_archive


def _png(line: tuple[int, int, int, int], size: int = 28) -> bytes:
    img = Image.new("L", (size, size), 0)
    ImageDraw.Draw(img).line(line, fill=255, width=3)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def sources(tmp_path: Path) -> tuple[Path, Path, Path]:
    cmnist = tmp_path / "cmnist"
    (cmnist / "allgr").mkdir(parents=True)
    rows = ["letters81,filename"]
    for index, line in ((0, (4, 4, 4, 24)), (42, (4, 14, 24, 14)), (1, (4, 4, 24, 24))):
        for i in range(6):
            name = f"{index}_{i}.png"
            (cmnist / "allgr" / name).write_bytes(_png(line))
            rows.append(f"{index},{name}")
    (cmnist / "info_all5.csv").write_text("\n".join(rows), encoding="utf-8")
    mnist = tmp_path / "mnist"
    for digit, line in ((0, (4, 4, 24, 4)), (1, (14, 2, 14, 26))):
        folder = mnist / "training" / str(digit)
        folder.mkdir(parents=True)
        for i in range(6):
            (folder / f"{i}.png").write_bytes(_png(line))
    return cmnist, mnist, _make_archive(tmp_path / "Cyrillic.zip", per_class=6)


def test_class_label_splits_or_merges_case() -> None:
    assert class_label("а", upper=True) == "А"
    assert class_label("А", upper=False) == "а"
    assert class_label("о", upper=True) == "О/о"
    assert class_label("О", upper=False) == "О/о"


def test_cmnist_class_mapping() -> None:
    assert cmnist_class(0) == "а"
    assert cmnist_class(1) is None  # Kazakh letter
    assert cmnist_class(42) == "А"
    assert cmnist_class(500) is None


@pytest.mark.parametrize("use_mnist", [True, False])
def test_build_save_load_roundtrip(
    sources: tuple[Path, Path, Path], tmp_path: Path, use_mnist: bool
) -> None:
    cmnist, mnist, archive = sources
    charset = build_charset(cmnist, archive, per_class=5, mnist_dir=mnist if use_mnist else None)
    assert set(charset.sources) == {"digits", "cmnist", "comnist"}
    assert charset.features.shape[1] == 256
    assert {"0", "1", "а", "А"} <= set(charset.labels) or not use_mnist
    path = tmp_path / "out" / "charset.npz"
    save_charset(charset, path)
    features, labels = load_charset(path)
    assert features.shape == charset.features.shape
    assert list(labels) == list(charset.labels)


def test_load_charset_rejects_bad_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.npz"
    np.savez(bad, other=np.zeros(3))
    with pytest.raises(ValueError, match="not a character set"):
        load_charset(bad)
    wrong = tmp_path / "wrong.npz"
    np.savez(wrong, features=np.zeros((2, 5)), labels=np.array(["a", "b"]))
    with pytest.raises(ValueError, match="unexpected shape"):
        load_charset(wrong)


def test_cli_build_dataset_and_train_all(sources: tuple[Path, Path, Path], tmp_path: Path) -> None:
    cmnist, mnist, archive = sources
    out = tmp_path / "charset.npz"
    runner = CliRunner()
    built = runner.invoke(
        app,
        [
            "build-dataset",
            "--cmnist-dir", str(cmnist),
            "--comnist-zip", str(archive),
            "--mnist-dir", str(mnist),
            "--output", str(out),
            "--per-class", "5",
        ],
    )  # fmt: skip
    assert built.exit_code == 0, built.output
    models = tmp_path / "models"
    trained = runner.invoke(
        app, ["train", "all", "--data", str(out), "--output-dir", str(models), "--cv", "2"]
    )
    assert trained.exit_code == 0, trained.output
    assert (models / "all.joblib").is_file()
    assert (models / "all.json").is_file()


def test_train_if_missing_skips_existing_model(
    sources: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    cmnist, mnist, archive = sources
    out = tmp_path / "charset.npz"
    runner = CliRunner()
    runner.invoke(
        app,
        [
            *("build-dataset", "--cmnist-dir", str(cmnist), "--comnist-zip", str(archive)),
            *("--mnist-dir", str(mnist), "--output", str(out), "--per-class", "5"),
        ],
    )
    models = tmp_path / "models"
    args = ["train", "all", "--data", str(out), "--output-dir", str(models), "--cv", "2"]
    assert runner.invoke(app, args).exit_code == 0
    first = (models / "all.joblib").stat().st_mtime_ns
    skipped = runner.invoke(app, [*args, "--if-missing"])
    assert skipped.exit_code == 0, skipped.output
    assert (models / "all.joblib").stat().st_mtime_ns == first
