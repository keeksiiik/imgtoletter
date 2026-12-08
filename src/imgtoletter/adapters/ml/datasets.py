"""Dataset loading."""

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_digits


def load_digits_dataset() -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Load the bundled sklearn ``digits`` dataset (8x8 images, values 0..16).

    Returns:
        Feature matrix of shape ``(n, 64)`` and integer labels of shape ``(n,)``.
    """
    data = load_digits()
    return data.data.astype(np.float64), data.target.astype(np.int64)
