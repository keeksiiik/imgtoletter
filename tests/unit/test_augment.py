import numpy as np
import pytest

from imgtoletter.adapters.ml.augment import augment_images


def test_augment_sizes_groups_and_originals_kept() -> None:
    x = np.arange(2 * 16, dtype=np.float64).reshape(2, 16)
    y = np.array([3, 5], dtype=np.int64)
    ax, ay, groups = augment_images(x, y)
    assert ax.shape == (12, 16)
    np.testing.assert_array_equal(ax[:2], x)
    assert list(ay[:2]) == [3, 5]
    assert sorted(set(groups)) == [0, 1]
    assert list(groups[:4]) == [0, 1, 0, 1]


def test_shift_and_thickening_change_pixels() -> None:
    img = np.zeros((4, 4))
    img[1, 1] = 8.0
    ax, _, _ = augment_images(img.reshape(1, 16), np.array([0], dtype=np.int64))
    shifted = ax[1].reshape(4, 4)
    assert shifted[1, 2] == 8.0 or shifted[1, 0] == 8.0
    thick = ax[-1].reshape(4, 4)
    assert np.count_nonzero(thick) > 1


def test_rejects_non_square_features() -> None:
    with pytest.raises(ValueError, match="square"):
        augment_images(np.zeros((2, 10)), np.zeros(2, dtype=np.int64))
