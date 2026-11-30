# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/FRC_lib.py at d799720.
# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Tools_lib.py at d799720.
"""Windows, radial profiles and smoothing of images and curves."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray


def hann_window_2d(shape: tuple[int, int]) -> NDArray[np.float64]:
    """Return a two-dimensional Hann window of `shape`, rows first."""
    height, width = shape
    x = np.arange(height)
    y = np.arange(width)
    x_grid, y_grid = np.meshgrid(x, y)
    window = 0.5 * (1 - np.cos((2 * np.pi * x_grid) / (height - 1)))
    window *= 0.5 * (1 - np.cos((2 * np.pi * y_grid) / (width - 1)))
    return window.T


def radial_sigmoid(R: NDArray[np.float64], T: float, S: float) -> NDArray[np.float64]:
    """Return a sigmoid of the radius `R` that falls from 1 to 0 around `T`.

    `S` sets the width of the fall.
    """
    return 1 / (1 + np.exp((R - T) / S))


def radial_profile(
    data: NDArray[Any], center: Sequence[float]
) -> tuple[NDArray[np.complex128], NDArray[np.intp]]:
    """Sum a two-dimensional array over rings of whole-pixel radius around `center`.

    The sums are complex, so a complex array keeps its imaginary part. The
    second array counts the pixels of each ring.
    """
    y, x = np.indices(data.shape)
    r = np.sqrt((x - center[0]) ** 2 + (y - center[1]) ** 2)
    r = r.astype(int)

    tbin = np.bincount(r.ravel(), np.real(data).ravel()).astype(np.complex128)
    tbin += 1j * np.bincount(r.ravel(), np.imag(data).ravel())

    nr = np.bincount(r.ravel())
    radialprofile = tbin

    return radialprofile, nr


def smooth(
    x: NDArray[Any], y: NDArray[Any]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Smooth a curve with LOWESS on a grid 100 times finer.

    The curve is first interpolated linearly onto the finer grid, and each
    point of the result is fitted to the nearest 5 % of the interpolated
    points.
    """
    x_interp = np.linspace(x[0], x[-1], num=100 * len(x))
    y_interp = np.interp(x_interp, x, y)

    return x_interp, lowess(y_interp, x_interp, 0.05)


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
