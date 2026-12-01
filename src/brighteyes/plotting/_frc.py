# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/FRC_lib.py at d799720.
"""Fourier ring correlation curves."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    Array = NDArray[Any]


def plot_frc(
    res_um: float,
    k: Array,
    frc: Array,
    k_interp: Array,
    frc_smooth: Array,
    th: Array,
    fig: Figure | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Plot FRC curves with their threshold."""
    if fig == None or ax == None:
        fig, ax = plt.subplots()

    ax.plot(k, frc, ".", label="FRC - raw")
    ax.plot(k_interp, frc_smooth, "-", linewidth=3, label="FRC - smoothed")
    ax.plot(k_interp, th, linewidth=3, label="Threshold")

    ax.legend()

    idx = (np.abs(k_interp - 1 / res_um)).argmin()

    ax.plot(k_interp[idx], frc_smooth[idx], "o", markersize=6)

    k_max = k[-1] * np.sqrt(2) / 2
    ax.set_xlim((0, k_max))
    ax.set_ylim((-0.05, 1.05))

    ax.set_xlabel(r"k ($\mathregular{\mu m ^{-1}}$)")
    ax.set_ylabel("FRC")

    ax.set_title(f"Resolution = {res_um:.3f}" + r" $\mathregular{\mu m}$")

    return fig, ax
