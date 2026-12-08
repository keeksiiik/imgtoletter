"""Training-data augmentation for square, flattened grayscale images."""

import math

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import grey_dilation, shift

_SHIFTS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def augment_images(
    features: NDArray[np.float64], labels: NDArray[np.int64]
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Add one-pixel shifts and a thickened copy of every image.

    Hand-drawn input differs from the clean ``digits`` samples in position and stroke
    width; these perturbations make the classifier less brittle to both.

    Args:
        features: Matrix ``(n, side*side)`` of flattened square images.
        labels: Integer labels of shape ``(n,)``.

    Returns:
        Augmented features, labels and ``groups`` (index of the source sample, to be used
        with group-aware cross-validation so copies never straddle a split).

    Raises:
        ValueError: If the feature vectors are not flattened square images.
    """
    side = math.isqrt(features.shape[1])
    if side * side != features.shape[1]:
        raise ValueError("features are not flattened square images")
    images = features.reshape(-1, side, side)
    variants = [images]
    variants.extend(
        np.stack([shift(img, (dy, dx), order=0) for img in images]) for dx, dy in _SHIFTS
    )
    variants.append(np.stack([grey_dilation(img, size=(2, 2)) for img in images]))
    count = len(variants)
    aug_x = np.concatenate(variants).reshape(-1, features.shape[1])
    aug_y = np.tile(labels, count)
    groups = np.tile(np.arange(len(labels), dtype=np.int64), count)
    return aug_x, aug_y, groups
