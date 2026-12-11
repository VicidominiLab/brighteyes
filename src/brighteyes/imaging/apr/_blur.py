"""Gaussian blur of images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy import ndimage as ndi

if TYPE_CHECKING:
    from numpy.typing import NDArray


# TODO: move to common
def gaussian_blur(
    image: NDArray[Any], sigma: float, *, channel_axis: int | None = None
) -> NDArray[np.floating[Any]]:
    """Blur an image with a Gaussian kernel along every axis but `channel_axis`.

    An integer image is first converted to float64, scaled by the largest
    value of its dtype, so unsigned values fall in [0, 1] and signed values in
    [-1, 1]. A boolean image becomes float64 and a float16 image float32. The
    kernel reaches 4 standard deviations, and the image edges extend by
    repeating the nearest value.
    """
    match image.dtype.kind:
        case "u":
            image = np.multiply(
                image, 1.0 / np.iinfo(image.dtype).max, dtype=np.float64
            )
        case "i":
            image = np.multiply(
                image, 1.0 / np.iinfo(image.dtype).max, dtype=np.float64
            )
            np.maximum(image, -1.0, out=image)
        case "b":
            image = image.astype(np.float64)
        case "f" if image.dtype == np.float16:
            image = image.astype(np.float32)
    sigmas = [sigma] * image.ndim
    if channel_axis is not None:
        sigmas[channel_axis] = 0
    return cast(
        "NDArray[np.floating[Any]]",
        ndi.gaussian_filter(image, sigmas, mode="nearest", cval=0, truncate=4.0),
    )
