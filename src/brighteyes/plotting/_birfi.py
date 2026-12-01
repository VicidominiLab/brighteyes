# Origin: VicidominiLab/birfi, src/birfi/utils.py at 4ea6c4d.
# Origin: VicidominiLab/birfi, src/birfi/birfi.py at 4ea6c4d.
"""Decays of each channel, with the fits and the forward model of BIRFI."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import matplotlib.pyplot as plt
import numpy as np

from ..common import partial_convolution

if TYPE_CHECKING:
    import torch
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    from ..imaging.birfi.birfi import Birfi


def plot_channels(
    x: np.ndarray[Any, Any] | torch.Tensor,
    y: np.ndarray[Any, Any] | torch.Tensor,
    color: str = "C0",
    linestyle: str = "solid",
    marker: str | None = None,
    sharex: bool = True,
    sharey: bool = True,
    figsize: tuple[float, float] | None = None,
    xlabel: str = "Time (ns)",
    ylabel: str = "Intensity",
    fig: Figure | None = None,
    ax: Axes | NDArray[Any] | None = None,
) -> tuple[Figure, NDArray[Any]]:
    """Plot each channel in a separate subplot."""
    if np.ndim(y) != 2:
        raise ValueError("y must be a 2D array")

    _, C = y.shape
    nrows = int(np.ceil(np.sqrt(C)))
    ncols = int(np.ceil(C / nrows))

    if figsize is None:
        figsize = (4 * ncols, 3 * nrows)

    if fig is None or ax is None:
        fig, ax = plt.subplots(
            nrows, ncols, sharex=sharex, sharey=sharey, figsize=figsize
        )

    ax = np.array(ax).reshape(-1)

    for c in range(C):
        ax[c].plot(x, y[:, c], color=color, linestyle=linestyle, marker=marker)
        ax[c].set_title(f"Channel {c}")
        if c % ncols == 0:
            ax[c].set_ylabel(ylabel)
        if c // ncols == nrows - 1:
            ax[c].set_xlabel(xlabel)

    for c in range(C, len(ax)):
        ax[c].axis("off")

    fig.tight_layout()

    return fig, ax


def _plot_measured_with_curve(
    time: NDArray[Any],
    measured: NDArray[Any],
    curve: NDArray[Any],
    color: str,
    labels: list[str],
    anchor: tuple[float, float],
    bounds: list[tuple[float, float]] | None = None,
) -> None:
    """Draw the measured decay of each channel as points and a curve as a line.

    `bounds` holds the start and end time of each channel's decay, drawn as
    dashed lines before the legend, so the legend's third entry shows them.
    """
    fig, ax = plot_channels(time, measured, color="k", linestyle="none", marker=".")
    fig, ax = plot_channels(time, curve, color=color, linestyle="-", fig=fig, ax=ax)
    for axes, (start, end) in zip(ax, bounds or []):
        axes.axvline(start, color="grey", linestyle="--", alpha=0.5)
        axes.axvline(end, color="grey", linestyle="--", alpha=0.5)
    fig.legend(labels, loc="upper right", bbox_to_anchor=anchor)


def plot_birfi_fit(estimator: Birfi) -> None:
    """Plot measured data, fitted curves, and decay bounds.

    Raises
    ------
    RuntimeError
        If the estimator has not generated its fitted curves yet.
    """
    if estimator.data_fit is None:
        raise RuntimeError("Run generate_data_fit() first.")

    t0 = cast("torch.Tensor", estimator.t0)
    t1 = cast("torch.Tensor", estimator.t1)
    bounds = [
        (
            estimator.time[int(t0[c])].item(),
            estimator.time[int(t1[c])].item(),
        )
        for c in range(estimator.num_channels)
    ]
    _plot_measured_with_curve(
        estimator.time.cpu().numpy(),
        estimator.data.cpu().numpy(),
        estimator.data_fit.cpu().numpy(),
        "r",
        ["Raw", "Fit", "Fitting interval"],
        (0.98, 0.95),
        bounds,
    )


def plot_birfi_forward_model(estimator: Birfi) -> None:
    """Plot measured data against the convolved response model.

    Raises
    ------
    RuntimeError
        If the estimator has not deconvolved the data yet.
    """
    if estimator.irf is None:
        raise RuntimeError("Run richardson_lucy_deconvolution() first.")

    forward = partial_convolution(
        estimator.irf,
        cast("torch.Tensor", estimator.kernel),
        dim1="xc",
        dim2="x",
        axis="x",
        fourier=(False, False),
    )
    params = cast("dict[str, torch.Tensor]", estimator.params)
    forward += params["C"].unsqueeze(0).to(forward.device)
    _plot_measured_with_curve(
        estimator.time.cpu().numpy(),
        estimator.data.cpu().numpy(),
        forward.cpu().numpy(),
        "g",
        ["Measured", r"IRF $\otimes$ Exp"],
        (0.95, 0.95),
    )
