"""Pillow/NumPy implementation of the image preprocessing port."""

import io
import logging
from typing import override

import numpy as np
from numpy.typing import NDArray
from PIL import Image, ImageOps, UnidentifiedImageError
from pillow_heif import register_heif_opener
from scipy.ndimage import (
    binary_dilation,
    gaussian_filter,
    grey_dilation,
    label,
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

register_heif_opener()  # lets Pillow open HEIC/HEIF photos from iPhones

ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "HEIF"})
_LIGHT_BACKGROUND_THRESHOLD = 127
_INK_FRACTION = 0.2
# Empirically tuned on rendered sklearn digits: larger margins hurt accuracy because the
# training digits fill almost the whole 8x8 frame.
_MARGIN_FRACTION = 0.02
# Photos (camera JPEGs, large images) get extra cleaning; canvas drawings are left as is.
_PHOTO_MIN_SIDE = 400
_PHOTO_WORK_SIDE = 1024
_PHOTO_INK_FRACTION = 0.35
_PHOTO_STROKE_FRACTION = 0.04
_MIN_COMPONENT_SHARE = 0.1  # drop specks smaller than this share of the largest blob


def _otsu(values: NDArray[np.float64]) -> float:
    """Otsu threshold of a 0..255 image."""
    hist, edges = np.histogram(values, bins=64, range=(0, 255))
    centers = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(hist)
    total = weight[-1]
    mean = np.cumsum(hist * centers)
    w0 = weight[:-1]
    w1 = total - w0
    valid = (w0 > 0) & (w1 > 0)
    m0 = mean[:-1] / np.where(valid, w0, 1)
    m1 = (mean[-1] - mean[:-1]) / np.where(valid, w1, 1)
    between = np.where(valid, w0 * w1 * (m0 - m1) ** 2, 0.0)
    return float(centers[int(np.argmax(between))])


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
        if not is_photo:
            return self._finish(self._ink_on_dark(gray), _INK_FRACTION, thicken=False)
        return self._photo_features(gray)

    def _photo_features(self, gray: NDArray[np.uint8]) -> NDArray[np.float64]:
        """Try the more plausible stroke polarity first, then the other one.

        Strokes cover a small compact part of the picture, so the polarity whose
        flattened image has fewer bright pixels is tried first.
        """
        options = []
        for ink in (255 - gray, gray):  # dark strokes on light paper first
            cleaned, coverage = self._clean_photo(ink)
            options.append((coverage, ink, cleaned))
        for _, ink, cleaned in sorted(options, key=lambda option: option[0]):
            for candidate in (cleaned, ink):
                try:
                    return self._finish(candidate, _PHOTO_INK_FRACTION, thicken=True)
                except EmptyImageError:
                    continue
        raise EmptyImageError("no strokes found")

    def _finish(
        self, ink: NDArray[np.uint8], ink_fraction: float, *, thicken: bool
    ) -> NDArray[np.float64]:
        cropped = self._crop_to_strokes(ink, ink_fraction)
        if thicken:
            cropped = self._thicken(cropped)
        return self._downscale(self._pad_to_square(cropped))

    def _decode_gray(self, raw: bytes) -> tuple[NDArray[np.uint8], bool]:
        if len(raw) > self._max_bytes:
            raise ImageTooLargeError(f"payload larger than {self._max_bytes} bytes")
        try:
            with Image.open(io.BytesIO(raw)) as img:
                if img.format not in ALLOWED_FORMATS:
                    raise UnsupportedImageFormatError(f"unsupported format: {img.format}")
                if img.width * img.height > self._max_pixels:
                    raise ImageTooLargeError("image resolution too large")
                is_photo = img.format in {"JPEG", "HEIF"} or max(img.size) > _PHOTO_MIN_SIDE
                if is_photo:
                    img.draft("RGB", (_PHOTO_WORK_SIDE * 2, _PHOTO_WORK_SIDE * 2))
                img.load()
                work: Image.Image = img
                if is_photo:
                    work = ImageOps.exif_transpose(img)
                    work.thumbnail((_PHOTO_WORK_SIDE, _PHOTO_WORK_SIDE), Image.Resampling.LANCZOS)
                rgba = work.convert("RGBA")
        # Pillow reports damaged data inconsistently: besides OSError it raises SyntaxError
        # ("broken PNG file") and ValueError (unusual modes, malformed EXIF).
        except (
            UnidentifiedImageError,
            OSError,
            SyntaxError,
            ValueError,
            Image.DecompressionBombError,
        ) as exc:
            logger.warning("could not decode image: %s", exc)
            raise InvalidImageError("payload is not a valid image") from exc
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        flat = Image.alpha_composite(background, rgba).convert("L")
        return np.asarray(flat, dtype=np.uint8), is_photo

    @staticmethod
    def _clean_photo(ink: NDArray[np.uint8]) -> tuple[NDArray[np.uint8], float]:
        """Remove uneven lighting and specks from a photo (strokes bright on dark).

        Returns the cleaned image and the share of pixels that look like strokes.
        """
        size = max(ink.shape)
        smooth = gaussian_filter(ink.astype(np.float64), 1.0)
        background = gaussian_filter(minimum_filter(smooth, size=max(3, size // 5)), size / 30)
        flat = np.clip(smooth - background, 0, 255)
        if flat.max() <= 0:
            return np.asarray(flat, dtype=np.uint8), 1.0
        threshold = _otsu(flat)
        mask = flat > threshold
        labels, count = label(binary_dilation(mask, iterations=max(1, size // 200)))
        if count > 1:
            areas = np.bincount(labels.ravel(), minlength=count + 1)
            areas[0] = 0
            edge = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
            inner = areas.copy()
            inner[edge] = 0  # table edges and frames touch the border; a symbol does not
            if inner.max() > 0:
                areas = inner
            keep = np.flatnonzero(areas >= areas.max() * _MIN_COMPONENT_SHARE)
            flat = np.where(np.isin(labels, keep), flat, 0)
        return np.asarray(flat, dtype=np.uint8), float((flat > threshold).mean()) or 1.0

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
