# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/graph.py at 821248e.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/graph_tools.py at 85f0d96.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/tools_phasor.py at 85f0d96.
"""Lifetime histograms, lifetime maps and their equalized color axis."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import ScalarFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable

from ..common import (
    crop_border,
    threshold_lifetime_map,
    weighted_lifetime_statistics,
)
from ._colormaps import _equal_luminance_colors
from ._images import _add_scale_bar, show_flim

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

    FloatArray = NDArray[np.float64]


def _format_histogram_axis(
    ax: Any, lifetime_axis: str = "x", count_label: str = "Pixel counts"
) -> None:
    if lifetime_axis == "x":
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set_xlabel("Lifetime (ns)")
        ax.set_ylabel(count_label)
    elif lifetime_axis == "y":
        ax.xaxis.tick_top()
        ax.xaxis.set_label_position("top")
        ax.set_xlabel(count_label)
        ax.set_ylabel("Lifetime (ns)")
    else:
        raise ValueError("lifetime_axis must be 'x' or 'y'")

    formatter = ScalarFormatter(useMathText=True)
    formatter.set_powerlimits((3, 3))
    if lifetime_axis == "x":
        ax.yaxis.set_major_formatter(formatter)
    else:
        ax.xaxis.set_major_formatter(formatter)


def _gaussian_overlay(
    centers: FloatArray, counts: FloatArray, mean: float, std: float
) -> FloatArray:
    """Return a Gaussian at the bin centers, scaled to the total of the counts."""
    curve = np.exp(-0.5 * ((centers - mean) / std) ** 2)
    if np.sum(curve) > 0:
        curve = curve * (np.sum(counts) / np.sum(curve))
    return curve


def plot_lifetime_histogram(
    lifetime: ArrayLike,
    weights: ArrayLike | None = None,
    lifetime_bounds: tuple[float, float] | None = None,
    bins: int = 500,
    ax: Any = None,
    color: str = "yellowgreen",
    edgecolor: str = "darkgreen",
    gaussian: bool = True,
    label: str | None = None,
    lifetime_axis: str = "x",
    count_label: str = "Pixel counts",
) -> Any:
    """Plot a lifetime histogram with optional intensity weights and Gaussian overlay."""
    if ax is None:
        _, ax = plt.subplots()
    if lifetime_axis not in {"x", "y"}:
        raise ValueError("lifetime_axis must be 'x' or 'y'")

    values = np.asarray(lifetime, dtype=float).ravel()
    mask = np.isfinite(values)
    if weights is not None:
        weights = np.asarray(weights, dtype=float).ravel()
        if weights.size != values.size:
            raise ValueError("weights must match lifetime size")
        mask &= np.isfinite(weights) & (weights > 0)
        weights = weights[mask]
    values = values[mask]

    hist, edges = np.histogram(
        values, bins=bins, range=lifetime_bounds, weights=weights
    )
    centers = 0.5 * (edges[:-1] + edges[1:])
    if lifetime_axis == "x":
        ax.plot(
            centers,
            hist,
            drawstyle="steps-mid",
            color=edgecolor,
            linewidth=1.5,
            label=label,
        )
        ax.fill_between(centers, hist, step="mid", facecolor=color, alpha=0.6)
    else:
        ax.plot(
            hist,
            centers,
            drawstyle="steps-mid",
            color=edgecolor,
            linewidth=1.5,
            label=label,
        )
        ax.fill_betweenx(centers, hist, step="mid", facecolor=color, alpha=0.6)

    if gaussian and values.size > 1:
        mean, rms = weighted_lifetime_statistics(values, weights=weights)
        if np.isfinite(mean) and np.isfinite(rms) and rms > 0:
            curve = _gaussian_overlay(centers, hist, mean, rms)
            if lifetime_axis == "x":
                ax.plot(
                    centers,
                    curve,
                    color="red",
                    linewidth=2,
                    label=f"mu={mean:.2f} ns, sigma={rms:.2f} ns",
                )
                ax.axvline(mean, color="red", linestyle="--", linewidth=1)
            else:
                ax.plot(
                    curve,
                    centers,
                    color="red",
                    linewidth=2,
                    label=f"mu={mean:.2f} ns, sigma={rms:.2f} ns",
                )
                ax.axhline(mean, color="red", linestyle="--", linewidth=1)
            ax.legend(loc="upper right")

    _format_histogram_axis(ax, lifetime_axis=lifetime_axis, count_label=count_label)
    return ax


def _prepare_lifetime_display(
    intensity: ArrayLike, lifetime: ArrayLike, crop: int, threshold: float
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray | None]:
    """Crop a FLIM map for display, and keep the lifetimes of its bright pixels.

    The cropped intensity and lifetime come first, then the lifetimes and
    intensities of the pixels above `threshold` of the whole map.

    Raises
    ------
    ValueError
        If the intensity and the lifetime differ in shape.
    """
    intensity = np.asarray(intensity, dtype=float)
    lifetime = np.asarray(lifetime, dtype=float)
    if intensity.shape != lifetime.shape:
        raise ValueError("intensity and lifetime must have the same shape")

    display_intensity = crop_border(intensity, crop)
    display_lifetime = crop_border(lifetime, crop)
    hist_lifetime, hist_intensity, _ = threshold_lifetime_map(
        lifetime,
        intensity=intensity,
        threshold=threshold,
    )
    return display_intensity, display_lifetime, hist_lifetime, hist_intensity


def plot_lifetime_summary(
    intensity: ArrayLike,
    lifetime: ArrayLike,
    pxsize: float,
    pxdwelltime: float,
    lifetime_bounds: tuple[float, float] = (1.0, 5.0),
    crop: int = 0,
    threshold: float = 0.05,
    bins: int = 500,
    colormap: str = "turbo",
    weighted_histogram: bool = True,
    fig: Any = None,
) -> Any:
    """Show a FLIM map together with a thresholded lifetime histogram."""
    display_intensity, display_lifetime, hist_lifetime, hist_intensity = (
        _prepare_lifetime_display(intensity, lifetime, crop, threshold)
    )
    hist_weights = hist_intensity if weighted_histogram else None

    if fig is None:
        fig = plt.figure(figsize=(13, 6))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.4, 1.0], wspace=0.25)
    ax_map = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[0, 1])

    show_flim(
        display_intensity,
        display_lifetime,
        pxsize,
        pxdwelltime,
        lifetime_bounds=lifetime_bounds,
        fig=fig,
        ax=ax_map,
        colormap=colormap,
    )
    ax_map.set_title("Lifetime map")
    plot_lifetime_histogram(
        hist_lifetime,
        weights=hist_weights,
        lifetime_bounds=lifetime_bounds,
        bins=bins,
        ax=ax_hist,
    )
    ax_hist.set_title("Thresholded lifetime histogram")

    fig.tight_layout()
    return fig, (ax_map, ax_hist)


def plot_equalized_lifetime_summary(
    intensity: ArrayLike,
    lifetime: ArrayLike,
    pxsize: float,
    pxdwelltime: float,
    lifetime_bounds: tuple[float, float] = (1.0, 8.0),
    crop: int = 0,
    threshold: float = 0.05,
    bins: int = 500,
    colormap: str = "turbo",
    equalization_reference: ArrayLike | None = None,
    equalization_strength: float = 4.0,
    equalization_bins: int = 4096,
    colorbar_ticks: int = 12,
    fig: Any = None,
) -> Any:
    """Compare linear and equalized FLIM hue axes and show the lifetime histogram."""
    display_intensity, display_lifetime, hist_lifetime, _ = _prepare_lifetime_display(
        intensity, lifetime, crop, threshold
    )
    if equalization_reference is None:
        equalization_reference = hist_lifetime

    if fig is None:
        fig = plt.figure(figsize=(9, 18))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.35, 1.55, 0.75], hspace=0.35)

    ax_linear = fig.add_subplot(gs[0, 0])
    show_flim(
        display_intensity,
        display_lifetime,
        pxsize,
        pxdwelltime,
        lifetime_bounds=lifetime_bounds,
        fig=fig,
        ax=ax_linear,
        colormap=colormap,
    )
    ax_linear.set_title("Linear hue axis")

    ax_equalized = fig.add_subplot(gs[1, 0])
    show_flim_equalized(
        display_intensity,
        display_lifetime,
        pxsize,
        pxdwelltime,
        lifetime_bounds=lifetime_bounds,
        fig=fig,
        ax=ax_equalized,
        colormap=colormap,
        equalization_reference=equalization_reference,
        equalization_strength=equalization_strength,
        equalization_bins=equalization_bins,
        colorbar_ticks=colorbar_ticks,
    )
    ax_equalized.set_title(
        f"Equalized hue axis (strength={equalization_strength:.1f}, bins={equalization_bins})"
    )

    ax_hist = fig.add_subplot(gs[2, 0])
    plot_lifetime_histogram(
        hist_lifetime,
        lifetime_bounds=lifetime_bounds,
        bins=bins,
        ax=ax_hist,
        gaussian=False,
    )
    ax_hist.set_title("Thresholded lifetime histogram")

    fig.tight_layout()
    return fig, (ax_linear, ax_equalized, ax_hist)


def _finite_bounds(array: ArrayLike) -> list[float]:
    """Return finite lower and upper bounds for an array."""
    finite = np.asarray(array, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return [0.0, 1.0]
    lower = float(np.min(finite))
    upper = float(np.max(finite))
    if np.isclose(lower, upper):
        upper = lower + 1.0
    return [lower, upper]


def build_lifetime_equalizer(
    reference_lifetime: ArrayLike,
    lifetime_bounds: Sequence[float],
    weights: ArrayLike | None = None,
    n_quantiles: int = 2048,
    strength: float = 1.0,
    equalization_bins: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Build a lifetime-to-equalized-axis mapping from a reference distribution."""
    low, high = map(float, lifetime_bounds)
    if np.isclose(low, high):
        return np.array([low, high + 1.0]), np.array([0.0, 1.0])

    strength = float(strength)
    if strength <= 0.0:
        return np.array([low, high]), np.array([0.0, 1.0])

    reference_lifetime = np.asarray(reference_lifetime, dtype=float).ravel()
    if weights is None:
        weights = None
    else:
        weights = np.asarray(weights, dtype=float).ravel()
        if weights.size != reference_lifetime.size:
            raise ValueError("weights must match reference_lifetime size")

    mask = np.isfinite(reference_lifetime)
    mask &= (reference_lifetime >= low) & (reference_lifetime <= high)
    if weights is not None:
        mask &= np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return np.array([low, high]), np.array([0.0, 1.0])

    if equalization_bins is None:
        n_bins = max(int(n_quantiles) - 1, 32)
    else:
        n_bins = max(int(equalization_bins), 32)

    histogram, edges = np.histogram(
        reference_lifetime[mask],
        bins=n_bins,
        range=(low, high),
        weights=None if weights is None else weights[mask],
    )
    histogram = histogram.astype(float)
    histogram = np.power(histogram, strength)
    keep = histogram > 0.0
    if not np.any(keep):
        return np.array([low, high]), np.array([0.0, 1.0])

    support = 0.5 * (edges[:-1] + edges[1:])
    support = support[keep]
    histogram = histogram[keep]
    cumulative = np.cumsum(histogram)
    equalized_axis = (cumulative - 0.5 * histogram) / cumulative[-1]
    support = np.concatenate(([low], support, [high]))
    equalized_axis = np.concatenate(([0.0], equalized_axis, [1.0]))
    return support, equalized_axis


def apply_lifetime_equalizer(
    lifetime: ArrayLike, support: ArrayLike, equalized_axis: ArrayLike
) -> Any:
    """Map lifetime values onto a precomputed equalized axis."""
    lifetime = np.asarray(lifetime, dtype=float)
    support = np.asarray(support, dtype=float)
    equalized_axis = np.asarray(equalized_axis, dtype=float)
    clipped = np.clip(lifetime, support[0], support[-1])
    equalized = np.interp(clipped, support, equalized_axis, left=0.0, right=1.0)
    equalized[~np.isfinite(lifetime)] = np.nan
    return equalized


def equalized_lifetime_ticks(
    reference_lifetime: ArrayLike,
    lifetime_bounds: Sequence[float],
    weights: ArrayLike | None = None,
    n_ticks: int = 6,
    n_quantiles: int = 2048,
    strength: float = 1.0,
    equalization_bins: int | None = None,
) -> tuple[FloatArray, FloatArray]:
    """Return equalized-axis tick positions together with their lifetime labels."""
    support, equalized_axis = build_lifetime_equalizer(
        reference_lifetime,
        lifetime_bounds,
        weights=weights,
        n_quantiles=n_quantiles,
        strength=strength,
        equalization_bins=equalization_bins,
    )
    tick_pos = np.linspace(0.0, 1.0, int(n_ticks))
    tick_values = np.interp(tick_pos, equalized_axis, support)
    return tick_pos, tick_values


def _normalize_intensity(
    image: ArrayLike, intensity_bounds: Sequence[float]
) -> FloatArray:
    """Normalize finite intensity values to the requested range."""
    low, high = map(float, intensity_bounds)
    image = np.asarray(image, dtype=float)
    clipped = np.clip(image, low, high)
    normalized = (clipped - low) / max(high - low, np.finfo(float).eps)
    normalized[~np.isfinite(image)] = 0.0
    return cast("FloatArray", normalized)


def _flim_rgb_from_equalized_axis(
    image: ArrayLike,
    equalized_lifetime: ArrayLike,
    intensity_bounds: Sequence[float],
    colormap: str,
) -> FloatArray:
    """Map intensity and equalized lifetime arrays to RGB values."""
    cmap_array = _equal_luminance_colors(colormap)
    n_colors = cmap_array.shape[0]
    intensity = _normalize_intensity(image, intensity_bounds)
    equalized_lifetime = np.asarray(equalized_lifetime, dtype=float)
    invalid = ~np.isfinite(image) | ~np.isfinite(equalized_lifetime)
    equalized_lifetime = np.clip(np.nan_to_num(equalized_lifetime, nan=0.0), 0.0, 1.0)
    idx = np.clip(
        np.floor(equalized_lifetime * (n_colors - 1)).astype(int), 0, n_colors - 1
    )
    rgb = cmap_array[idx] * intensity[..., None]
    rgb[invalid] = 0.0
    return cast("FloatArray", rgb)


def show_flim_equalized(
    image: ArrayLike,
    lifetime: ArrayLike,
    pxsize: float,
    pxdwelltime: float,
    lifetime_bounds: Sequence[float] | None = None,
    intensity_bounds: Sequence[float] | None = None,
    colormap: str = "gist_rainbow",
    fig: Any = None,
    ax: Any = None,
    equalization_reference: ArrayLike | None = None,
    equalization_weights: ArrayLike | None = None,
    n_quantiles: int = 2048,
    colorbar_ticks: int = 6,
    equalization_strength: float = 1.0,
    equalization_bins: int | None = None,
) -> tuple[Any, Any]:
    """Show a FLIM image using an equalized lifetime axis for the hue mapping."""
    image = np.asarray(image, dtype=float)
    lifetime = np.asarray(lifetime, dtype=float)
    pxsize = float(np.asarray(pxsize).squeeze())
    pxdwelltime = float(np.asarray(pxdwelltime).squeeze())

    if intensity_bounds is None:
        intensity_bounds = _finite_bounds(image)
    if lifetime_bounds is None:
        lifetime_bounds = _finite_bounds(lifetime)
    if equalization_reference is None:
        equalization_reference = lifetime

    support, equalized_axis = build_lifetime_equalizer(
        equalization_reference,
        lifetime_bounds,
        weights=equalization_weights,
        n_quantiles=n_quantiles,
        strength=equalization_strength,
        equalization_bins=equalization_bins,
    )
    lifetime_equalized = apply_lifetime_equalizer(lifetime, support, equalized_axis)
    rgb = _flim_rgb_from_equalized_axis(
        image, lifetime_equalized, intensity_bounds, colormap
    )

    if fig is None or ax is None:
        fig, ax = plt.subplots()

    img_extent = (0, image.shape[1] * pxsize, 0, image.shape[0] * pxsize)
    ax.imshow(rgb, extent=img_extent)
    ax.axis("off")

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.05)
    n_bar = 256
    intensity_gradient = np.linspace(intensity_bounds[0], intensity_bounds[1], n_bar)
    equalized_gradient = np.linspace(0.0, 1.0, n_bar)
    intensity_grid = np.tile(intensity_gradient, (n_bar, 1)).T
    equalized_grid = np.tile(equalized_gradient, (n_bar, 1))
    rgb_colorbar = _flim_rgb_from_equalized_axis(
        intensity_grid, equalized_grid, intensity_bounds, colormap
    )
    rgb_colorbar = np.moveaxis(rgb_colorbar, 0, 1)
    cax.imshow(
        rgb_colorbar,
        origin="lower",
        aspect="auto",
        extent=(intensity_bounds[0], intensity_bounds[1], 0.0, 1.0),
    )
    cax.set_xticks([int(intensity_bounds[0]), int(intensity_bounds[1])])
    cax.set_xlabel(f"Counts/{pxdwelltime} " + "$\\mathregular{\\mu s}$")
    tick_pos = np.linspace(0.0, 1.0, int(colorbar_ticks))
    tick_values = np.interp(tick_pos, equalized_axis, support)
    cax.set_yticks(tick_pos)
    cax.set_yticklabels([f"{tick:.2f}" for tick in tick_values])
    cax.set_ylabel("Lifetime (ns, equalized axis)")
    cax.yaxis.tick_right()
    cax.yaxis.set_label_position("right")

    _add_scale_bar(ax, 1)
    plt.tight_layout()
    return fig, ax
