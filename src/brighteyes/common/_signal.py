"""Filters and smoothers for images and curves."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
from scipy import ndimage as ndi

if TYPE_CHECKING:
    from numpy.typing import NDArray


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


def lowess(
    y: NDArray[np.floating[Any]], x: NDArray[np.floating[Any]], frac: float
) -> NDArray[np.float64]:
    """Smooth a curve by locally weighted linear regression.

    Each point gets the value at its `x` of a straight line fitted to its
    `int(frac * len(x))` nearest neighbours. The fit weights a neighbour by
    the tricube of its distance divided by the distance of the farthest
    neighbour. Points with equal `x` share the fit of the first of them, and a
    point with fewer than two neighbours of non-zero weight keeps its `y`.

    Parameters
    ----------
    y, x
        The curve, with `x` sorted in ascending order.
    frac
        Fraction of the points each local fit uses.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = x.size
    k = min(max(int(frac * n + 1e-10), 2), n)
    # the k nearest neighbours of a point start at the first window whose
    # middle is not below it
    left = np.searchsorted((x[: n - k] + x[k:]) / 2.0, x, side="left")
    radius = np.fmax(x - x[left], x[left + k - 1] - x)
    fitted = np.empty(n)
    block = max(1, 2**20 // k)
    for start in range(0, n, block):
        rows = slice(start, start + block)
        window = left[rows, None] + np.arange(k)
        x_near, y_near, x_here = x[window], y[window], x[rows, None]
        weights = np.abs(x_near - x_here) / radius[rows, None]
        weights = weights * weights * weights
        weights = 1.0 - weights
        weights = weights * weights * weights
        enough = np.count_nonzero(weights > 1e-12, axis=1) >= 2
        weights /= weights.sum(axis=1, keepdims=True)
        # cumsum adds left to right, so its rounding is that of a plain loop
        mean = np.cumsum(weights * x_near, axis=1)[:, -1:]
        spread = np.cumsum(weights * ((x_near - mean) * (x_near - mean)), axis=1)
        spread = np.fmax(spread[:, -1:], 1e-12)
        influence = weights * (1.0 + (x_here - mean) * (x_near - mean) / spread)
        fit = np.cumsum(influence * y_near, axis=1)[:, -1]
        fitted[rows] = np.where(enough, fit, y[rows])
    return fitted[np.searchsorted(x, x, side="left")]
