import hashlib
import io
import zipfile
from pathlib import Path
from types import TracebackType
from typing import Self

import pytest
from PIL import Image, ImageDraw
from typer.testing import CliRunner

from imgtoletter.adapters.ml import datasets
from imgtoletter.adapters.ml.datasets import download_comnist, load_letters_dataset
from imgtoletter.adapters.ml.trainer import train_model
from imgtoletter.cli import app
from imgtoletter.domain.modes import LETTERS

STROKES = {
    "#U0410": (140, 20, 140, 260),  # vertical line
    "#U0411": (20, 140, 260, 140),  # horizontal line
    "#U0412": (30, 30, 250, 250),  # diagonal
}


def _stroke_png(line: tuple[int, int, int, int], width: int) -> bytes:
    img = Image.new("RGBA", (278, 278), (0, 0, 0, 0))
    ImageDraw.Draw(img).line(line, fill=(0, 0, 0, 255), width=width)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_archive(path: Path, per_class: int = 20) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Cyrillic/", b"")
        for folder, line in STROKES.items():
            for i in range(per_class):
                zf.writestr(f"Cyrillic/{folder}/{i}.png", _stroke_png(line, 8 + i % 5))
        zf.writestr("Cyrillic/I/skipped.png", _stroke_png((10, 10, 200, 10), 8))
        zf.writestr("Cyrillic/#U0410/broken.png", b"not a png")
        zf.writestr("Cyrillic/#U0410/blank.png", _png_blank())
        zf.writestr("Cyrillic/readme.txt", b"ignored")
    return path


def _png_blank() -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (278, 278), (0, 0, 0, 0)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def archive(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _make_archive(tmp_path_factory.mktemp("zip") / "Cyrillic.zip")


def test_loads_letters_decodes_names_and_skips_unusable(archive: Path) -> None:
    features, labels = load_letters_dataset(archive)
    assert features.shape == (60, LETTERS.side**2)
    assert set(labels) == {"А", "Б", "В"}
    assert features.max() == pytest.approx(LETTERS.max_value)


def test_unescaped_folder_names_are_accepted(tmp_path: Path) -> None:
    path = tmp_path / "u.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Cyrillic/Ж/1.png", _stroke_png((140, 20, 140, 260), 10))
    _, labels = load_letters_dataset(path)
    assert list(labels) == ["Ж"]


def test_empty_archive_rejected(tmp_path: Path) -> None:
    path = tmp_path / "e.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("Cyrillic/readme.txt", b"x")
    with pytest.raises(ValueError, match="no letter images"):
        load_letters_dataset(path)


def test_oversized_member_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets, "_MAX_MEMBER_BYTES", 100)
    path = _make_archive(tmp_path / "big.zip", per_class=1)
    with pytest.raises(ValueError, match="too large"):
        load_letters_dataset(path)


def test_too_many_members_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets, "_MAX_MEMBERS", 2)
    path = _make_archive(tmp_path / "many.zip", per_class=1)
    with pytest.raises(ValueError, match="too many"):
        load_letters_dataset(path)


def test_training_on_letters_mode(archive: Path) -> None:
    features, labels = load_letters_dataset(archive)
    result = train_model(
        features,
        labels,
        mode=LETTERS,
        param_grid={"svc__C": [10.0], "svc__gamma": ["scale"]},
        cv=2,
    )
    assert result.info.mode == "letters"
    assert result.info.classes == ("А", "Б", "В")
    assert result.info.accuracy >= 0.9


def test_cli_trains_letters_from_local_archive(archive: Path, tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        [
            "train",
            "letters",
            "--data",
            str(archive),
            "--output-dir",
            str(tmp_path / "models"),
            "--cv",
            "2",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (tmp_path / "models" / "letters.joblib").is_file()


class _FakeResponse:
    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        return None

    def read(self, size: int) -> bytes:
        return self._buf.read(size)


def test_download_verifies_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = b"archive-bytes"
    monkeypatch.setattr(datasets.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(payload))
    monkeypatch.setattr(datasets, "COMNIST_SHA256", hashlib.sha256(payload).hexdigest())
    target = download_comnist(tmp_path / "d" / "Cyrillic.zip")
    assert target.read_bytes() == payload


def test_download_rejects_wrong_checksum(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(b"evil"))
    target = tmp_path / "Cyrillic.zip"
    with pytest.raises(ValueError, match="checksum"):
        download_comnist(target)
    assert not target.exists()


def test_download_rejects_oversized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(datasets, "_MAX_ARCHIVE_BYTES", 5)
    monkeypatch.setattr(
        datasets.urllib.request, "urlopen", lambda *a, **k: _FakeResponse(b"x" * 20)
    )
    with pytest.raises(ValueError, match="larger"):
        download_comnist(tmp_path / "Cyrillic.zip")
    assert not (tmp_path / "Cyrillic.zip").exists()


def test_cli_downloads_when_archive_missing(
    tmp_path: Path, archive: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[Path] = []

    def fake_download(dest: Path) -> Path:
        calls.append(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(archive.read_bytes())
        return dest

    monkeypatch.setattr("imgtoletter.cli.download_comnist", fake_download)
    monkeypatch.setenv("IMGTOLETTER_DATA_DIR", str(tmp_path / "data"))
    result = CliRunner().invoke(
        app, ["train", "letters", "--output-dir", str(tmp_path / "m"), "--cv", "2"]
    )
    assert result.exit_code == 0, result.output
    assert calls == [tmp_path / "data" / "Cyrillic.zip"]
