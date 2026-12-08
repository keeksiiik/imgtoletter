"""Pillow/NumPy implementation of the image preprocessing port."""

import io
import logging
from typing import override

import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

from imgtoletter.domain.errors import (
    EmptyImageError,
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedImageFormatError,
)
from imgtoletter.domain.ports import ImagePreprocessor

logger = logging.getLogger(__name__)

ALLOWED_FORMATS = frozenset({"PNG", "JPEG"})
_LIGHT_BACKGROUND_THRESHOLD = 127
_INK_FRACTION = 0.2
# Empirically tuned on rendered sklearn digits: larger margins hurt accuracy because the
# training digits fill almost the whole 8x8 frame.
_MARGIN_FRACTION = 0.02


class PillowPreprocessor(ImagePreprocessor):
    """Normalises a hand-drawn image to the sklearn ``digits`` feature format.

    Pipeline: decode and validate, flatten alpha onto white, grayscale, invert if the
    background is light, crop to the stroke bounding box, pad to a centred square with a
    margin, downscale to ``side x side`` and rescale intensities to ``0..max_value``.
    """

    def __init__(
        self,
        side: int = 8,
        max_value: float = 16.0,
        max_bytes: int = 1_048_576,
        max_pixels: int = 4_000_000,
        margin_fraction: float = _MARGIN_FRACTION,
    ) -> None:
        """Initialise the preprocessor.

        Args:
            side: Output image side length in pixels.
            max_value: Maximum intensity in the output (16 for ``digits``).
            max_bytes: Maximum accepted payload size in bytes.
            max_pixels: Maximum accepted width * height.
            margin_fraction: Empty border around the strokes, as a fraction of their size.
        """
        self._side = side
        self._max_value = max_value
        self._max_bytes = max_bytes
        self._max_pixels = max_pixels
        self._margin_fraction = margin_fraction

    @override
    def to_features(self, raw: bytes) -> NDArray[np.float64]:
        gray = self._decode_gray(raw)
        ink = self._ink_on_dark(gray)
        cropped = self._crop_to_strokes(ink)
        squared = self._pad_to_square(cropped)
        return self._downscale(squared)

    def _decode_gray(self, raw: bytes) -> NDArray[np.uint8]:
        if len(raw) > self._max_bytes:
            raise ImageTooLargeError(f"payload larger than {self._max_bytes} bytes")
        try:
            with Image.open(io.BytesIO(raw)) as img:
                if img.format not in ALLOWED_FORMATS:
                    raise UnsupportedImageFormatError(f"unsupported format: {img.format}")
                if img.width * img.height > self._max_pixels:
                    raise ImageTooLargeError("image resolution too large")
                img.load()
                rgba = img.convert("RGBA")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            logger.warning("could not decode image: %s", exc)
            raise InvalidImageError("payload is not a valid image") from exc
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return np.asarray(Image.alpha_composite(background, rgba).convert("L"), dtype=np.uint8)

    @staticmethod
    def _ink_on_dark(gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Return the image with bright strokes on a dark background."""
        border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
        if np.median(border) > _LIGHT_BACKGROUND_THRESHOLD:
            return 255 - gray
        return gray

    @staticmethod
    def _crop_to_strokes(ink: NDArray[np.uint8]) -> NDArray[np.uint8]:
        background = int(np.median(ink))
        contrast = ink.astype(np.int16) - background
        peak = int(contrast.max())
        if peak <= 0:
            raise EmptyImageError("no strokes found")
        rows, cols = np.nonzero(contrast > peak * _INK_FRACTION)
        if rows.size == 0:
            raise EmptyImageError("no strokes found")
        cropped = np.clip(contrast, 0, None)[
            rows.min() : rows.max() + 1, cols.min() : cols.max() + 1
        ]
        return cropped.astype(np.uint8)

    def _pad_to_square(self, cropped: NDArray[np.uint8]) -> NDArray[np.uint8]:
        height, width = cropped.shape
        size = max(height, width)
        margin = round(size * self._margin_fraction)
        canvas = np.zeros((size + 2 * margin, size + 2 * margin), dtype=np.uint8)
        top = margin + (size - height) // 2
        left = margin + (size - width) // 2
        canvas[top : top + height, left : left + width] = cropped
        return canvas

    def _downscale(self, squared: NDArray[np.uint8]) -> NDArray[np.float64]:
        small = Image.fromarray(squared).resize((self._side, self._side), Image.Resampling.LANCZOS)
        arr = np.asarray(small, dtype=np.float64)
        peak = arr.max()
        if peak <= 0:
            raise EmptyImageError("no strokes found after downscaling")
        return (arr / peak * self._max_value).reshape(-1)
