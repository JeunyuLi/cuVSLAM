"""Image preprocessing before tracking and visualization."""

from typing import Any

import numpy as np


def preprocess_stereo(
    left: np.ndarray, right: np.ndarray, config: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the stereo pair to track and display.

    `config` is the camera yaml. This build does not modify the images.
    """
    del config
    return left, right
