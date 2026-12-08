import io

import numpy as np
import pytest
from PIL import Image, ImageDraw

from imgtoletter.adapters.preprocessing.pillow_preprocessor import PillowPreprocessor
from imgtoletter.domain.errors import (
    EmptyImageError,
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedImageFormatError,
)


def _png(img: Image.Image, fmt: str = "PNG") -> bytes:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return buf.getvalue()


def _drawn(size: int = 100, *, ink: int = 0, bg: int = 255, box=(30, 20, 60, 80)) -> Image.Image:
    img = Image.new("L", (size, size), bg)
    ImageDraw.Draw(img).rectangle(box, fill=ink)
    return img


@pytest.fixture
def pre() -> PillowPreprocessor:
    return PillowPreprocessor()


@pytest.mark.parametrize(("ink", "bg"), [(0, 255), (255, 0)])
def test_light_and_dark_backgrounds_give_same_features(
    pre: PillowPreprocessor, ink: int, bg: int
) -> None:
    reference = pre.to_features(_png(_drawn(ink=0, bg=255)))
    result = pre.to_features(_png(_drawn(ink=ink, bg=bg)))
    np.testing.assert_allclose(result, reference)


def test_output_shape_and_range(pre: PillowPreprocessor) -> None:
    features = pre.to_features(_png(_drawn()))
    assert features.shape == (64,)
    assert features.dtype == np.float64
    assert features.min() >= 0
    assert features.max() == pytest.approx(16.0)


def test_position_and_scale_invariance(pre: PillowPreprocessor) -> None:
    a = pre.to_features(_png(_drawn(100, box=(10, 10, 40, 70))))
    b = pre.to_features(_png(_drawn(200, box=(100, 60, 160, 180))))
    np.testing.assert_allclose(a, b, atol=1.0)


def test_transparent_png_strokes_are_detected(pre: PillowPreprocessor) -> None:
    img = Image.new("RGBA", (80, 80), (0, 0, 0, 0))
    ImageDraw.Draw(img).line((20, 10, 60, 70), fill=(0, 0, 0, 255), width=6)
    features = pre.to_features(_png(img))
    assert features.max() == pytest.approx(16.0)


def test_jpeg_is_accepted(pre: PillowPreprocessor) -> None:
    features = pre.to_features(_png(_drawn().convert("RGB"), "JPEG"))
    assert features.shape == (64,)


@pytest.mark.parametrize("color", [0, 255])
def test_blank_image_raises_empty(pre: PillowPreprocessor, color: int) -> None:
    with pytest.raises(EmptyImageError):
        pre.to_features(_png(Image.new("L", (50, 50), color)))


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\ngarbage"])
def test_garbage_raises_invalid(pre: PillowPreprocessor, payload: bytes) -> None:
    with pytest.raises(InvalidImageError):
        pre.to_features(payload)


def test_truncated_png_raises_invalid(pre: PillowPreprocessor) -> None:
    data = _png(_drawn())
    with pytest.raises(InvalidImageError):
        pre.to_features(data[: len(data) // 2])


def test_unsupported_format_rejected(pre: PillowPreprocessor) -> None:
    with pytest.raises(UnsupportedImageFormatError):
        pre.to_features(_png(_drawn(), "GIF"))


def test_payload_size_limit() -> None:
    small = PillowPreprocessor(max_bytes=10)
    with pytest.raises(ImageTooLargeError):
        small.to_features(_png(_drawn()))


def test_resolution_limit() -> None:
    small = PillowPreprocessor(max_pixels=100)
    with pytest.raises(ImageTooLargeError):
        small.to_features(_png(_drawn()))


def test_custom_output_size() -> None:
    features = PillowPreprocessor(side=28, max_value=255.0).to_features(_png(_drawn()))
    assert features.shape == (784,)
    assert features.max() == pytest.approx(255.0)
