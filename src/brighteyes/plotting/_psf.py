# Origin: VicidominiLab/s2ISM, src/s2ism/psf_estimator.py at 10bb5fc.
"""The curve of the out-of-focus search over a PSF stack."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray


def plot_out_of_focus_curve(
    discrepancy: NDArray[Any], plane_spacing: float, optimal_depth: float
) -> tuple[Figure, Axes]:
    """Plot how much each plane of a PSF stack differs from the focal plane.

    The curve is drawn against the depth of each plane, and the plane chosen as
    out of focus is marked with a dot and a dashed line.

    Parameters
    ----------
    discrepancy
        The KL divergence or the Pearson correlation of each plane with the
        first, as the out-of-focus search returns it.
    plane_spacing
        The distance between two planes of the stack.
    optimal_depth
        The depth of the chosen plane.
    """
    depth = np.arange(len(discrepancy)) * plane_spacing
    index = round(optimal_depth / plane_spacing)
    fig, ax = plt.subplots()
    ax.plot(depth, discrepancy)
    ax.plot(optimal_depth, discrepancy[index], "ro")
    ax.vlines(
        optimal_depth,
        0,
        discrepancy[index],
        linestyles="dashed",
        label="optimal_depth",
    )
    return fig, ax
