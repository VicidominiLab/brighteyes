# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/tools_phasor.py at 85f0d96.
"""Phasor plots, with the universal circle and lifetime guides."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors
from matplotlib.pyplot import gca
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ..common import flatten_finite, phasor_to_polar, tau_m, tau_phi
from ._images import show_flim

if TYPE_CHECKING:
    from numpy.typing import NDArray

    Array = NDArray[Any]


def plot_universal_circle(ax: Any = None) -> None:
    """Draw the universal circle and the unit circle on the current axes."""
    if ax is None:
        ax = gca()
    n = np.linspace(0, 2 * np.pi)
    g = 0.5 * (np.cos(n) + 1)
    s = 0.5 * np.sin(n)
    ax.plot(g, s, "--")
    n = np.linspace(0, 2 * np.pi)
    g = np.cos(n)
    s = np.sin(n)
    ax.plot(g, s, "--")
    ax.plot([-1.1, 1.1], [0, 0], "--k")
    ax.plot([0, 0], [-1.1, 1.1], "--k")


def plot_tau(list_value: Any = None, dfd_freq: float = 41.48e6, ax: Any = None) -> None:
    """Plot lifetime guides on the universal circle."""
    if ax is None:
        ax = gca()

    if list_value is None:
        list_value = np.array([1, 2, 3, 4, 6, 9, 16]) * 1e-9

    for i in list_value:
        x0 = np.cos(np.arctan(2 * np.pi * i * dfd_freq))
        y0 = np.sin(np.arctan(2 * np.pi * i * dfd_freq))
        x = [0, x0]
        y = [0, y0]
        phasor_to_polar(x0, y0)

        ttt = y0 / x0
        x0 = 1 / (1 + ttt**2)
        y0 = np.sqrt(0.25 - (x0 - 0.5) ** 2)
        x = [0, x0]
        y = [0, y0]

        phasor_to_polar(x0, y0)
        ax.plot(x, y, ".k")

        gamma = np.arctan2(y0, x0 - 0.5)

        ax.text(
            0.57 * np.cos(gamma) + 0.5,
            0.57 * np.sin(gamma),
            f" {int(i * 1e9)} ns",
            horizontalalignment="center",
            verticalalignment="center",
            color="red",
        )


def plot_single_phasor(
    data: Array,
    correction_phi: float = 0,
    correction_m: float = 1.0,
    ax: Any = None,
) -> None:
    """Plot a histogram and its corrected phasor points."""
    N = sum(data)
    l = data.shape[0]
    w = np.linspace(0, 2 * np.pi, l)
    s = np.sin(w - correction_phi) / correction_m
    c = np.cos(w - correction_phi) / correction_m
    g0 = c * data
    s0 = s * data
    ax.plot(len(g0) * g0 / N, len(s0) * s0 / N, ".k")
    ax.plot(sum(g0 / N), sum(s0 / N), "or")
    ax.ylim(-10, 10)
    ax.xlim(-10, 10)
    ax.plot(np.cos(np.linspace(0, 2 * np.pi)), np.sin(np.linspace(0, 2 * np.pi)))


def plot_phasor(
    phasors: Array,
    bins_2dplot: int = 100,
    log_scale: bool = True,
    draw_universal_circle: bool = True,
    tau_labels: bool = True,
    quadrant: str = "all",
    fig: Any = None,
    ax: Any = None,
    dfd_freq: float = 41.48e6,
    cmap: str = "viridis",
) -> tuple[Any, Any]:
    """Plot phasor values and optional lifetime guides."""
    if fig is None:
        fig, ax = plt.subplots()
    elif fig is not None and ax is None:
        ax = gca()
    phasors_flat = flatten_finite(phasors)

    if draw_universal_circle == True:
        plot_universal_circle(ax)

    if log_scale:
        im = ax.hist2d(
            np.real(phasors_flat),
            np.imag(phasors_flat),
            range=[[-1, 1], [-1, 1]],
            bins=bins_2dplot,
            norm=colors.LogNorm(),
            cmap=cmap,
        )
    else:
        im = ax.hist2d(
            np.real(phasors_flat),
            np.imag(phasors_flat),
            range=[[-1, 1], [-1, 1]],
            bins=bins_2dplot,
            cmap=cmap,
        )

    if quadrant == "all":
        ax.set_xlim(-1.1, 1.1)
        ax.set_ylim(-1.1, 1.1)
    elif quadrant == "first":
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(0, 0.6)

    if tau_labels == True:
        plot_tau(ax=ax, dfd_freq=dfd_freq)

    ax.set_xlabel("g")
    ax.set_ylabel("s")

    ax.set_aspect("equal", "box")

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    plt.colorbar(im[-1], cax=cax)
    cax.set_ylabel("Pixel counts")

    fig.tight_layout()

    return fig, ax


def plot_flim_image(
    data_4D: Array,
    phasors_calibrated: Array,
    method: str = "tau_phi",
    pxsize: float = 0.04,
    pxdwelltime: float = 91,
    lifetime_bounds: tuple[float, float] = (1, 2.5),
    log_scale: bool = False,
    dfd_freq: float = 40e6,
) -> None:
    """Plot a lifetime map and its calibrated phasors."""
    if method == "tau_phi":
        data_histograms = data_4D.sum((-2, -1))
        lifetime = tau_phi(
            np.real(phasors_calibrated), np.imag(phasors_calibrated), dfd_freq=dfd_freq
        )
        fig = plt.figure(figsize=(9, 6))
        gs = fig.add_gridspec(4, 4)
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        ax2 = fig.add_subplot(gs[2:4, 0:2])
        plot_phasor(
            phasors_calibrated,
            bins_2dplot=200,
            log_scale=log_scale,
            quadrant="first",
            fig=fig,
            ax=ax1,
        )
        show_flim(
            data_histograms,
            lifetime * 1e9,
            pxsize=pxsize,
            pxdwelltime=pxdwelltime,
            lifetime_bounds=lifetime_bounds,
            fig=fig,
            ax=ax2,
        )
        fig.tight_layout()

    if method == "tau_m":
        data_histograms = data_4D.sum((-2, -1))
        lifetime = tau_m(
            np.real(phasors_calibrated), np.imag(phasors_calibrated), dfd_freq=dfd_freq
        )
        fig = plt.figure(figsize=(9, 6))
        gs = fig.add_gridspec(4, 4)
        ax1 = fig.add_subplot(gs[0:2, 0:2])
        ax2 = fig.add_subplot(gs[2:4, 0:2])
        plot_phasor(
            phasors_calibrated,
            bins_2dplot=200,
            log_scale=log_scale,
            quadrant="first",
            fig=fig,
            ax=ax1,
        )
        show_flim(
            data_histograms,
            lifetime * 1e9,
            pxsize=pxsize,
            pxdwelltime=pxdwelltime,
            lifetime_bounds=lifetime_bounds,
            fig=fig,
            ax=ax2,
        )
        fig.tight_layout()
