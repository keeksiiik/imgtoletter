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


def test_heic_is_accepted_and_matches_jpeg(pre: PillowPreprocessor) -> None:
    img = _drawn(500).convert("RGB")
    heic = pre.to_features(_png(img, "HEIF"))
    assert heic.shape == (64,)
    assert np.abs(heic - pre.to_features(_png(img, "JPEG"))).mean() < 1.0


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


def _photo(*, shadow: bool, noise: bool, orientation: int | None = None) -> bytes:
    """A large JPEG 'photo': dark L-shaped stroke on uneven, noisy paper."""
    rng = np.random.default_rng(0)
    width, height = 2400, 1800
    paper = np.full((height, width), 220.0)
    if shadow:
        paper = np.linspace(150, 235, width)[None, :] * np.ones((height, 1))
    if noise:
        paper = paper + rng.normal(0, 8, (height, width))
    img = Image.fromarray(np.clip(paper, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    draw.line([(1000, 500), (1000, 1300), (1500, 1300)], fill=30, width=40)
    buf = io.BytesIO()
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    img.convert("RGB").save(buf, format="JPEG", quality=85, exif=exif)
    return buf.getvalue()


def test_photo_with_shadow_and_noise_matches_clean_drawing() -> None:
    pre = PillowPreprocessor(side=16, max_value=255.0, max_bytes=10_000_000, max_pixels=50_000_000)
    clean = pre.to_features(_photo(shadow=False, noise=False))
    messy = pre.to_features(_photo(shadow=True, noise=True))
    assert np.corrcoef(clean, messy)[0, 1] > 0.9


def test_photo_exif_rotation_is_applied() -> None:
    pre = PillowPreprocessor(side=16, max_value=255.0, max_bytes=10_000_000, max_pixels=50_000_000)
    upright = pre.to_features(_photo(shadow=False, noise=False))
    rotated = pre.to_features(_photo(shadow=False, noise=False, orientation=6))
    assert not np.allclose(upright, rotated, atol=20)


def test_blank_photo_is_rejected() -> None:
    pre = PillowPreprocessor(max_bytes=10_000_000, max_pixels=50_000_000)
    blank = Image.new("RGB", (1600, 1200), (210, 210, 210))
    with pytest.raises(EmptyImageError):
        pre.to_features(_png(blank, "JPEG"))


def _photo_with(*, frame: bool = False, specks: bool = False, stroke: int = 40) -> bytes:
    img = Image.new("RGB", (2400, 1800), (215, 215, 215))
    draw = ImageDraw.Draw(img)
    if frame:
        draw.rectangle((0, 0, 2399, 1799), outline=(30, 30, 30), width=200)
    draw.line([(1000, 500), (1000, 1300), (1500, 1300)], fill=(30, 30, 30), width=stroke)
    if specks:
        for x, y in ((300, 400), (2000, 300), (400, 1400), (1900, 1500), (1200, 350)):
            draw.ellipse((x, y, x + 12, y + 12), fill=(60, 60, 60))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


@pytest.mark.parametrize(
    "kwargs", [{"frame": True}, {"specks": True}, {"stroke": 6}], ids=["frame", "specks", "thin"]
)
def test_photo_artifacts_do_not_change_the_symbol(kwargs: dict[str, bool | int]) -> None:
    pre = PillowPreprocessor(side=16, max_value=255.0, max_bytes=10_000_000, max_pixels=50_000_000)
    reference = pre.to_features(_photo_with())
    result = pre.to_features(_photo_with(**kwargs))
    assert np.corrcoef(reference, result)[0, 1] > 0.85


def test_light_stroke_on_dark_photo_is_recognised_as_stroke() -> None:
    pre = PillowPreprocessor(side=16, max_value=255.0, max_bytes=10_000_000, max_pixels=50_000_000)
    img = Image.new("RGB", (2400, 1800), (40, 40, 40))
    ImageDraw.Draw(img).line(
        [(1000, 500), (1000, 1300), (1500, 1300)], fill=(230, 230, 230), width=40
    )
    reference = pre.to_features(_photo_with())
    result = pre.to_features(_png(img, "JPEG"))
    assert np.corrcoef(reference, result)[0, 1] > 0.85
