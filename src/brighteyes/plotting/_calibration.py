# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/graph.py at 821248e.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/graph_tools.py at 85f0d96.
"""Figures of the calibration results of a BrightEyes MCS file."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import matplotlib.pyplot as plt
import numpy as np

from ..common import normalize_histogram
from ._lifetime import plot_lifetime_histogram

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import ArrayLike

# the errors a table raises for a column it does not hold: a mapping or a data
# frame raises KeyError, and a structured array ValueError or IndexError
_MISSING_COLUMN = (KeyError, IndexError, ValueError)


def _column(table: Any, name: str) -> np.ndarray:
    if hasattr(table, "__getitem__"):
        values = table[name]
        if hasattr(values, "to_numpy"):
            values = values.to_numpy()
        return np.asarray(values)
    raise TypeError("table must provide column access by name")


def _column_any(table: Any, names: Sequence[str]) -> np.ndarray:
    for name in names:
        try:
            return _column(table, name)
        except _MISSING_COLUMN:
            pass
    joined = ", ".join(names)
    raise KeyError(f"table must provide one of these columns: {joined}") from None


def _plot_vertical_value_histogram(
    values: np.ndarray,
    ax: Any,
    bins: Any,
    color: str | None = None,
    label: str | None = None,
    alpha: float = 0.22,
    linewidth: float = 1.4,
    gaussian: bool = False,
    show_stats: bool = False,
) -> None:
    values = np.asarray(values, dtype=float).ravel()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return

    mean = float(np.mean(values))
    std = float(np.std(values))
    stats_label = None
    if show_stats:
        stats_prefix = label if label is not None else "data"
        stats_label = f"{stats_prefix}: mu={mean:.3g}, std={std:.3g}"

    hist, edges = np.histogram(values, bins=bins)
    centers = 0.5 * (edges[:-1] + edges[1:])
    can_plot_gaussian = gaussian and values.size > 1 and np.isfinite(std) and std > 0
    hist_label = label
    if show_stats:
        hist_label = stats_label if not can_plot_gaussian else None

    hist_line = ax.plot(
        hist,
        centers,
        drawstyle="steps-mid",
        color=color,
        linewidth=linewidth,
        label=hist_label,
    )[0]
    color = hist_line.get_color()
    ax.fill_betweenx(centers, hist, step="mid", color=color, alpha=alpha)

    if can_plot_gaussian:
        curve = np.exp(-0.5 * ((centers - mean) / std) ** 2)
        if np.sum(curve) > 0:
            curve = curve * (np.sum(hist) / np.sum(curve))
        ax.plot(
            curve,
            centers,
            color=color,
            linewidth=2,
            label=stats_label,
        )


def plot_calibration_lifetime_summary(
    summary_table: Any, fig: Any = None, histogram_lifetime_axis: str = "y"
) -> Any:
    """Plot fitted calibration lifetime and reference lifetime by channel.

    The table may name its channel column `index`, as tables of older
    calibrations do.
    """
    channels = _column_any(summary_table, ("channel", "index"))
    tau = _column(summary_table, "tau_ns").astype(float)
    tau_err = _column(summary_table, "tau_err_ns").astype(float)
    tau_ref = _column(summary_table, "tau_reference_ns").astype(float)
    residual_error = _column(summary_table, "residual_error").astype(float)

    if fig is None:
        fig = plt.figure(figsize=(12, 6), constrained_layout=True)
    gs = fig.add_gridspec(
        2, 2, width_ratios=[4, 1.2], height_ratios=[1, 0.55], wspace=0.16
    )
    ax_tau = fig.add_subplot(gs[0, 0])
    share_lifetime_axis = ax_tau if histogram_lifetime_axis == "y" else None
    ax_hist = fig.add_subplot(gs[0, 1], sharey=share_lifetime_axis)
    ax_error = fig.add_subplot(gs[1, 0], sharex=ax_tau)
    ax_error_hist = fig.add_subplot(gs[1, 1], sharey=ax_error)

    ax_tau.errorbar(
        channels,
        tau,
        yerr=tau_err,
        fmt="o-",
        color="tab:blue",
        linewidth=2,
        markersize=5,
        capsize=3,
        label="Fitted lifetime",
    )
    if np.any(np.isfinite(tau_ref)):
        ax_tau.plot(
            channels, tau_ref, "o-", color="tab:orange", label="Reference lifetime"
        )
    mean_tau = np.nanmean(tau)
    std_tau = np.nanstd(tau)
    if np.isfinite(mean_tau):
        ax_tau.axhline(mean_tau, color="tab:blue", alpha=0.7)
        if np.isfinite(std_tau) and std_tau > 0:
            ax_tau.axhspan(
                mean_tau - std_tau, mean_tau + std_tau, color="tab:blue", alpha=0.08
            )
    ax_tau.set_ylabel("Lifetime (ns)")
    ax_tau.set_title("Calibration lifetime by channel")
    ax_tau.grid(True, alpha=0.3)
    ax_tau.legend(loc="best")

    plot_lifetime_histogram(
        tau,
        lifetime_bounds=None,
        bins=min(20, max(5, len(tau))),
        ax=ax_hist,
        gaussian=True,
        lifetime_axis=histogram_lifetime_axis,
        count_label="Channel count",
    )
    ax_hist.set_title("Lifetime distribution")
    if histogram_lifetime_axis == "y":
        ax_hist.tick_params(axis="y", labelleft=False, labelright=False)
        ax_hist.set_ylabel("")

    ax_error.plot(
        channels, residual_error, "o-", color="tab:red", linewidth=1.8, markersize=5
    )
    ax_error.set_xlabel("Channel")
    ax_error.set_ylabel("Fit RMSE")
    ax_error.grid(True, alpha=0.3)

    residual_error_bins = min(20, max(5, np.count_nonzero(np.isfinite(residual_error))))
    _plot_vertical_value_histogram(
        residual_error,
        ax_error_hist,
        bins=residual_error_bins,
        color="tab:red",
    )
    ax_error_hist.set_xlabel("Channel count")
    ax_error_hist.set_title("RMSE distribution")
    ax_error_hist.grid(True, alpha=0.25)
    ax_error_hist.tick_params(axis="y", labelleft=False, labelright=False)
    ax_error_hist.set_ylabel("")

    return fig, (ax_tau, ax_hist, ax_error)


def plot_calibration_shift_summary(
    summary_tables: Any,
    labels: Sequence[str] | None = None,
    reference_channel: int | None = None,
    fig: Any = None,
) -> Any:
    """Plot stored channel skew and common delay for one or more calibration groups.

    The lower panel draws the delay correction and the fitted delay, both with
    the fitted delay's error bars. A table of an older calibration has no
    `fitted_delay_ns` and `fitted_delay_err_ns` columns: for it the panel draws
    only the delay correction, with `delay_correction_err_ns` as its error bars.
    Such a table may also name its columns `index`, `channel_skew_bins` and
    `channel_skew_err_bins`.
    """
    if not isinstance(summary_tables, (list, tuple)):
        summary_tables = [summary_tables]
    if labels is None:
        labels = [f"group {idx + 1}" for idx in range(len(summary_tables))]

    if fig is None:
        fig = plt.figure(figsize=(16, 6.4), constrained_layout=True)
        gs = fig.add_gridspec(
            2,
            2,
            width_ratios=[6, 1.15],
            height_ratios=[1.2, 1],
            wspace=0.08,
            hspace=0.18,
        )
        ax_shift = fig.add_subplot(gs[0, 0])
        ax_shift_hist = fig.add_subplot(gs[0, 1], sharey=ax_shift)
        ax_delay = fig.add_subplot(gs[1, 0])
        ax_delay_hist = fig.add_subplot(gs[1, 1], sharey=ax_delay)
    else:
        if len(fig.axes) >= 4:
            ax_shift, ax_shift_hist, ax_delay, ax_delay_hist = fig.axes[:4]
        else:
            fig.clear()
            gs = fig.add_gridspec(
                2,
                2,
                width_ratios=[6, 1.15],
                height_ratios=[1.2, 1],
                wspace=0.08,
                hspace=0.18,
            )
            ax_shift = fig.add_subplot(gs[0, 0])
            ax_shift_hist = fig.add_subplot(gs[0, 1], sharey=ax_shift)
            ax_delay = fig.add_subplot(gs[1, 0])
            ax_delay_hist = fig.add_subplot(gs[1, 1], sharey=ax_delay)

    any_fitted_delay = False
    for table, label in zip(summary_tables, labels):
        channels = _column_any(table, ("channel", "index"))
        channel_skew = _column_any(table, ("channel_skew", "channel_skew_bins")).astype(
            float
        )
        channel_skew_err = _column_any(
            table,
            ("channel_skew_err", "channel_skew_err_bins"),
        ).astype(float)
        delay_correction = _column(table, "delay_correction_ns").astype(float)
        try:
            fitted_delay = _column(table, "fitted_delay_ns").astype(float)
            fitted_delay_err = _column(table, "fitted_delay_err_ns").astype(float)
        except _MISSING_COLUMN:
            fitted_delay = None

        shift_container = ax_shift.errorbar(
            channels,
            channel_skew,
            yerr=channel_skew_err,
            fmt="o-",
            linewidth=2,
            markersize=5,
            capsize=3,
            label=label,
        )
        if fitted_delay is None:
            delay_correction_err = _column(table, "delay_correction_err_ns").astype(
                float
            )
            delay_container = ax_delay.errorbar(
                channels,
                delay_correction,
                yerr=delay_correction_err,
                fmt="o--",
                linewidth=2,
                markersize=5,
                capsize=3,
                label=label,
            )
            delay_values = delay_correction
        else:
            any_fitted_delay = True
            delay_container = ax_delay.errorbar(
                channels,
                delay_correction,
                yerr=fitted_delay_err,
                fmt="o--",
                linewidth=2,
                markersize=5,
                capsize=3,
                label=f"{label} correction",
            )
            delay_container = ax_delay.errorbar(
                channels,
                fitted_delay,
                yerr=fitted_delay_err,
                fmt="o--",
                linewidth=2,
                markersize=5,
                capsize=3,
                label=f"{label} fitted",
            )
            delay_values = fitted_delay
        shift_color = shift_container.lines[0].get_color()
        delay_color = delay_container.lines[0].get_color()
        shift_bins = min(20, max(5, np.count_nonzero(np.isfinite(channel_skew))))
        delay_bins = min(20, max(5, np.count_nonzero(np.isfinite(delay_values))))
        _plot_vertical_value_histogram(
            channel_skew,
            ax_shift_hist,
            bins=shift_bins,
            color=shift_color,
            label=label,
            gaussian=True,
            show_stats=True,
        )
        _plot_vertical_value_histogram(
            delay_values,
            ax_delay_hist,
            bins=delay_bins,
            color=delay_color,
            label=label,
            gaussian=True,
            show_stats=True,
        )

    if reference_channel is not None:
        ax_shift.axvline(reference_channel, color="0.75", linestyle=":", linewidth=1.2)

    ax_shift.axhline(0, color="0.85", linestyle="--", linewidth=1)
    ax_shift.set_ylabel("Channel skew (bins)")
    ax_shift.set_title("Channel skew")
    ax_shift.grid(True, alpha=0.3)
    ax_shift.legend(loc="best")
    ax_shift_hist.axhline(0, color="0.85", linestyle="--", linewidth=1)
    ax_shift_hist.set_xlabel("Channel count")
    ax_shift_hist.set_title("Distribution")
    ax_shift_hist.grid(True, alpha=0.25)
    ax_shift_hist.tick_params(axis="y", labelleft=False, labelright=False)
    ax_shift_hist.set_ylabel("")
    handles, _ = ax_shift_hist.get_legend_handles_labels()
    if handles:
        ax_shift_hist.legend(loc="best", fontsize="small")

    ax_delay.axhline(0, color="0.85", linestyle="--", linewidth=1)
    ax_delay.set_xlabel("Channel")
    if any_fitted_delay:
        ax_delay.set_ylabel("Delay (ns)")
        ax_delay.set_title("Fitted and correction delay")
    else:
        ax_delay.set_ylabel("Delay correction (ns)")
        ax_delay.set_title("Delay correction")
    ax_delay.grid(True, alpha=0.3)
    ax_delay.legend(loc="best")
    ax_delay_hist.axhline(0, color="0.85", linestyle="--", linewidth=1)
    ax_delay_hist.set_xlabel("Channel count")
    ax_delay_hist.set_title("Distribution")
    ax_delay_hist.grid(True, alpha=0.25)
    ax_delay_hist.tick_params(axis="y", labelleft=False, labelright=False)
    ax_delay_hist.set_ylabel("")
    handles, _ = ax_delay_hist.get_legend_handles_labels()
    if handles:
        ax_delay_hist.legend(loc="best", fontsize="small")

    return fig, (ax_shift, ax_delay)


def plot_calibration_fit_traces(
    t: ArrayLike,
    traces: Mapping[str, ArrayLike | None],
    title: str | None = None,
    ax: Any = None,
    log_scale: bool = True,
) -> Any:
    """Plot normalized calibration histograms and fitted trace for one channel."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    t = np.asarray(t, dtype=float)

    default_styles = {
        "measured_trace": ("tab:blue", 1.0, 2.0),
        "reference_trace": ("tab:purple", 0.35, 1.5),
        "aligned_reference_trace": ("tab:purple", 0.9, 1.8),
        "irf_trace": ("tab:green", 0.35, 1.5),
        "aligned_irf_trace": ("tab:green", 0.9, 1.8),
        "fitted_trace": ("tab:red", 1.0, 2.0),
    }

    for name, values in traces.items():
        if values is None:
            continue
        color, alpha, linewidth = default_styles.get(name, (None, 0.9, 1.5))
        ax.plot(
            t,
            normalize_histogram(values),
            label=name,
            color=color,
            alpha=alpha,
            linewidth=linewidth,
        )

    if log_scale:
        ax.set_yscale("log")
    ax.set_xlabel("Time (ns)")
    ax.set_ylabel("Normalized counts")
    if title:
        ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    return ax


def plot_channel_skew_correction(
    irf_no_alignment: ArrayLike,
    irf_aligned: ArrayLike,
    data_no_alignment: ArrayLike,
    data_aligned: ArrayLike,
    irf_reversed: ArrayLike | None = None,
    data_reversed: ArrayLike | None = None,
    fig: Any = None,
    axs: Any = None,
) -> Any:
    """Compare summed IRF and data traces before and after channel-skew correction."""
    if fig is None or axs is None:
        fig, axs = plt.subplots(1, 2, figsize=(15, 5))

    axs[0].plot(irf_no_alignment, label="No correction", color="tab:blue", linewidth=1)
    if irf_reversed is not None:
        axs[0].plot(
            irf_reversed, label="Reversed correction", color="tab:orange", linewidth=1
        )
    axs[0].plot(irf_aligned, label="Corrected", color="black", linewidth=2)
    axs[0].set_title("Summed IRF")
    axs[0].set_xlabel("Time bin")
    axs[0].set_ylabel("Counts")
    axs[0].grid(True, linestyle=":")
    axs[0].legend()

    axs[1].plot(data_no_alignment, label="No correction", color="tab:blue", linewidth=1)
    if data_reversed is not None:
        axs[1].plot(
            data_reversed, label="Reversed correction", color="tab:orange", linewidth=1
        )
    axs[1].plot(data_aligned, label="Corrected", color="black", linewidth=2)
    axs[1].set_title("Summed data")
    axs[1].set_xlabel("Time bin")
    axs[1].set_ylabel("Counts")
    axs[1].set_yscale("log")
    axs[1].grid(True, linestyle=":")
    axs[1].legend()

    fig.tight_layout()
    return fig, axs
