"""Unified character set: digits plus Russian letters of both cases.

Three sources are combined into one training set (one model):

* MNIST digits (Y. LeCun, C. Cortes, C. Burges; CC BY-SA 3.0) when a PNG copy is given,
  otherwise sklearn ``digits`` (UCI) augmented and rendered like user input;
* CoMNIST, uppercase print-like letters (CC BY-SA 4.0, Gregory Vial);
* Cyrillic-MNIST, cursive letters of both cases (Tleubayev et al., LREC 2022).

Upper and lower case of letters that look alike when drawn are merged into one class
(``"О/о"``), following the Cyrillic-MNIST authors; ten letters keep separate classes.
"""

import csv
import io
import logging
import random
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy.ndimage import grey_dilation, shift
from sklearn.datasets import load_digits

from imgtoletter.adapters.ml.datasets import iter_comnist_images
from imgtoletter.adapters.preprocessing.pillow_preprocessor import PillowPreprocessor
from imgtoletter.domain.errors import InvalidImageError
from imgtoletter.domain.model_spec import IMAGE_SIDE, MAX_VALUE

logger = logging.getLogger(__name__)

# Letters whose capital and small forms are different shapes: separate classes.
CASE_SPLIT = frozenset("АБВГДЕЁЗРТ")
RUSSIAN_LOWER = frozenset("абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
# Cyrillic-MNIST label order (``letters81``): 42 lower-case letters, then upper-case ones.
_CMNIST_ALPHABET = "аәбвгғдеёжзийкқлмнңоөпрстуұүфхһцчшщъыіьэюя"
_NO_UPPER_CASE = frozenset("һьъ")
_CMNIST_UPPER = [c for c in _CMNIST_ALPHABET if c not in _NO_UPPER_CASE]
_CMNIST_LOWER_COUNT = len(_CMNIST_ALPHABET)
_CMNIST_MAX_PIXELS = 100_000
_CMNIST_MAX_BYTES = 200_000
_DIGIT_SHIFTS = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass(frozen=True, slots=True)
class Charset:
    """Preprocessed samples: features in ``0..255`` (uint8), labels and sources."""

    features: NDArray[np.uint8]
    labels: NDArray[np.str_]
    sources: NDArray[np.str_]


def class_label(letter: str, *, upper: bool) -> str:
    """Return the class label of a Russian letter.

    Args:
        letter: A Russian letter in any case.
        upper: Whether the sample is a capital letter.

    Returns:
        ``"А"`` / ``"а"`` for case-split letters, ``"О/о"`` for merged ones.
    """
    capital = letter.upper()
    if capital in CASE_SPLIT:
        return capital if upper else capital.lower()
    return f"{capital}/{capital.lower()}"


def cmnist_class(index: int) -> str | None:
    """Map a Cyrillic-MNIST ``letters81`` index to a class label.

    Args:
        index: Class index 0..80.

    Returns:
        The class label, or None for letters that are not in the Russian alphabet.
    """
    if index < _CMNIST_LOWER_COUNT:
        letter, upper = _CMNIST_ALPHABET[index], False
    elif index - _CMNIST_LOWER_COUNT < len(_CMNIST_UPPER):
        letter, upper = _CMNIST_UPPER[index - _CMNIST_LOWER_COUNT], True
    else:
        return None
    if letter not in RUSSIAN_LOWER:
        return None
    return class_label(letter, upper=upper)


def _cap(items: list[tuple[str, bytes]], limit: int, rng: random.Random) -> list[tuple[str, bytes]]:
    return rng.sample(items, limit) if len(items) > limit else items


def _digit_pngs(rng: random.Random, per_class: int) -> list[tuple[str, bytes]]:
    """Augmented sklearn digits rendered as PNG (shifts and thickened strokes)."""
    data = load_digits()
    by_digit: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    for image, target in zip(data.images, data.target, strict=True):
        variants = [image]
        variants += [shift(image, (dy, dx), order=0) for dx, dy in _DIGIT_SHIFTS]
        variants.append(grey_dilation(image, size=(2, 2)))
        for variant in variants:
            pixels = (np.clip(variant, 0, 16) / 16 * 255).astype(np.uint8)
            buf = io.BytesIO()
            Image.fromarray(pixels).resize((64, 64), Image.Resampling.NEAREST).save(
                buf, format="PNG"
            )
            by_digit[str(target)].append((str(target), buf.getvalue()))
    result: list[tuple[str, bytes]] = []
    for items in by_digit.values():
        result.extend(_cap(items, per_class, rng))
    return result


def _mnist_pngs(mnist_dir: Path, per_class: int, rng: random.Random) -> list[tuple[str, bytes]]:
    """MNIST training digits from a PNG tree ``<mnist_dir>/training/<digit>/*.png``."""
    result: list[tuple[str, bytes]] = []
    for digit in range(10):
        files = sorted((mnist_dir / "training" / str(digit)).glob("*.png"))
        for path in rng.sample(files, min(per_class, len(files))):
            result.append((str(digit), path.read_bytes()))
    return result


def _cmnist_pngs(cmnist_dir: Path, per_class: int, rng: random.Random) -> list[tuple[str, bytes]]:
    """Cyrillic-MNIST samples of the Russian letters, capped per source class."""
    by_class: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    with (cmnist_dir / "info_all5.csv").open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    by_index: dict[int, list[str]] = defaultdict(list)
    for row in rows:
        by_index[int(row["letters81"])].append(row["filename"])
    for index, names in sorted(by_index.items()):
        label = cmnist_class(index)
        if label is None:
            continue
        for name in rng.sample(names, min(per_class, len(names))):
            path = cmnist_dir / "allgr" / name
            if path.is_file() and path.stat().st_size <= _CMNIST_MAX_BYTES:
                by_class[label].append((label, path.read_bytes()))
    return [item for items in by_class.values() for item in items]


def _comnist_pngs(archive: Path, per_class: int, rng: random.Random) -> list[tuple[str, bytes]]:
    by_class: dict[str, list[tuple[str, bytes]]] = defaultdict(list)
    for letter, raw in iter_comnist_images(archive):
        label = class_label(letter, upper=True)
        by_class[label].append((label, raw))
    return [item for items in by_class.values() for item in _cap(items, per_class, rng)]


def _features(
    samples: Iterable[tuple[str, bytes]], source: str, preprocessor: PillowPreprocessor
) -> tuple[list[NDArray[np.uint8]], list[str], list[str]]:
    feats: list[NDArray[np.uint8]] = []
    labels: list[str] = []
    for label, raw in samples:
        try:
            feats.append(np.round(preprocessor.to_features(raw)).astype(np.uint8))
        except InvalidImageError:
            continue
        labels.append(label)
    return feats, labels, [source] * len(labels)


def build_charset(
    cmnist_dir: Path,
    comnist_archive: Path,
    *,
    per_class: int = 200,
    seed: int = 42,
    mnist_dir: Path | None = None,
) -> Charset:
    """Combine the three sources into one preprocessed character set.

    Args:
        cmnist_dir: Local clone of the Cyrillic-MNIST repository.
        comnist_archive: CoMNIST ``Cyrillic.zip``.
        per_class: Maximum samples taken per source class (digits: per digit).
        seed: Random seed for sampling.
        mnist_dir: Optional extracted MNIST PNG tree; sklearn digits are used if omitted.

    Returns:
        The combined :class:`Charset`.
    """
    rng = random.Random(seed)  # noqa: S311 - sampling, not cryptography
    preprocessor = PillowPreprocessor(
        side=IMAGE_SIDE,
        max_value=MAX_VALUE,
        max_bytes=_CMNIST_MAX_BYTES * 20,
        max_pixels=_CMNIST_MAX_PIXELS * 10,
    )
    parts = (
        (
            "digits",
            _mnist_pngs(mnist_dir, per_class * 2, rng)
            if mnist_dir is not None
            else _digit_pngs(rng, per_class * 2),
        ),
        ("cmnist", _cmnist_pngs(cmnist_dir, per_class, rng)),
        ("comnist", _comnist_pngs(comnist_archive, per_class, rng)),
    )
    feats: list[NDArray[np.uint8]] = []
    labels: list[str] = []
    sources: list[str] = []
    for name, samples in parts:
        f, lab, src = _features(samples, name, preprocessor)
        logger.info("%s: %d samples", name, len(lab))
        feats += f
        labels += lab
        sources += src
    return Charset(np.stack(feats), np.array(labels), np.array(sources))


def save_charset(charset: Charset, path: Path) -> None:
    """Write the character set as a compressed ``.npz`` file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, features=charset.features, labels=charset.labels, sources=charset.sources
    )


def load_charset(path: Path) -> tuple[NDArray[np.float64], NDArray[np.str_]]:
    """Load a saved character set as model-ready arrays.

    Args:
        path: ``.npz`` file written by :func:`save_charset`.

    Returns:
        Float features ``(n, side*side)`` and string labels.

    Raises:
        ValueError: If the file is missing keys or has an unexpected shape.
    """
    with np.load(path, allow_pickle=False) as data:
        try:
            features, labels = data["features"], data["labels"]
        except KeyError as exc:
            raise ValueError(f"{path} is not a character set file") from exc
    if features.ndim != 2 or features.shape[1] != IMAGE_SIDE**2 or len(features) != len(labels):
        raise ValueError(f"{path} has an unexpected shape")
    return features.astype(np.float64), labels.astype(str)
