"""Pillow/NumPy implementation of the image preprocessing port."""

import io
import logging
from typing import override

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy.ndimage import (
    gaussian_filter,
    grey_dilation,
    median_filter,
    minimum_filter,
)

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
# Photos (camera JPEGs, large images) get extra cleaning; canvas drawings are left as is.
_PHOTO_MIN_SIDE = 400
_PHOTO_WORK_SIDE = 640
_PHOTO_INK_FRACTION = 0.35
_PHOTO_STROKE_FRACTION = 0.04


class PillowPreprocessor(ImagePreprocessor):
    """Normalises a hand-drawn image to the sklearn ``digits`` feature format.

    Pipeline: decode and validate, flatten alpha onto white, grayscale, invert if the
    background is light, crop to the stroke bounding box, pad to a centred square with a
    margin, downscale to ``side x side`` and rescale intensities to ``0..max_value``.
    Photographs (JPEG or large images) additionally get EXIF rotation, downscaling,
    background flattening (shadows, paper texture), denoising and stroke thickening.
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
        gray, is_photo = self._decode_gray(raw)
        ink = self._ink_on_dark(gray)
        if is_photo:
            ink = self._clean_photo(ink)
        cropped = self._crop_to_strokes(ink, _PHOTO_INK_FRACTION if is_photo else _INK_FRACTION)
        if is_photo:
            cropped = self._thicken(cropped)
        squared = self._pad_to_square(cropped)
        return self._downscale(squared)

    def _decode_gray(self, raw: bytes) -> tuple[NDArray[np.uint8], bool]:
        if len(raw) > self._max_bytes:
            raise ImageTooLargeError(f"payload larger than {self._max_bytes} bytes")
        try:
            with Image.open(io.BytesIO(raw)) as img:
                if img.format not in ALLOWED_FORMATS:
                    raise UnsupportedImageFormatError(f"unsupported format: {img.format}")
                if img.width * img.height > self._max_pixels:
                    raise ImageTooLargeError("image resolution too large")
                is_photo = img.format == "JPEG" or max(img.size) > _PHOTO_MIN_SIDE
                if is_photo:
                    img.draft("RGB", (_PHOTO_WORK_SIDE * 2, _PHOTO_WORK_SIDE * 2))
                img.load()
                work: Image.Image = img
                if is_photo:
                    work = ImageOps.exif_transpose(img)
                    work.thumbnail((_PHOTO_WORK_SIDE, _PHOTO_WORK_SIDE), Image.Resampling.LANCZOS)
                rgba = work.convert("RGBA")
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            logger.warning("could not decode image: %s", exc)
            raise InvalidImageError("payload is not a valid image") from exc
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        flat = Image.alpha_composite(background, rgba).convert("L")
        return np.asarray(flat, dtype=np.uint8), is_photo

    @staticmethod
    def _clean_photo(ink: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Remove uneven lighting and speckle from a photo (strokes bright on dark)."""
        size = max(ink.shape)
        smooth = median_filter(ink, size=3)
        background = gaussian_filter(
            minimum_filter(smooth, size=max(3, size // 12)).astype(np.float64), size / 30
        )
        flat = np.clip(smooth.astype(np.float64) - background, 0, 255)
        return np.asarray(flat, dtype=np.uint8)

    @staticmethod
    def _thicken(cropped: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Thicken thin pen strokes so they resemble the training data."""
        width = round(max(cropped.shape) * _PHOTO_STROKE_FRACTION)
        if width < 2:
            return cropped
        return np.asarray(grey_dilation(cropped, size=(width, width)), dtype=np.uint8)

    @staticmethod
    def _ink_on_dark(gray: NDArray[np.uint8]) -> NDArray[np.uint8]:
        """Return the image with bright strokes on a dark background."""
        border = np.concatenate([gray[0], gray[-1], gray[:, 0], gray[:, -1]])
        if np.median(border) > _LIGHT_BACKGROUND_THRESHOLD:
            return 255 - gray
        return gray

    @staticmethod
    def _crop_to_strokes(
        ink: NDArray[np.uint8], ink_fraction: float = _INK_FRACTION
    ) -> NDArray[np.uint8]:
        background = int(np.median(ink))
        contrast = ink.astype(np.int16) - background
        peak = int(contrast.max())
        if peak <= 0:
            raise EmptyImageError("no strokes found")
        rows, cols = np.nonzero(contrast > peak * ink_fraction)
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
