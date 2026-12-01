"""Calibrate MCS files: fit each channel's decay to an IRF and align the channels."""

from ._calibrator import Calibrator, calibrate_file
from ._channel_skew import estimate_channel_skew
from ._fitting import (
    estimate_peak_shift,
    fit_decay,
    fit_decay_to_irf,
    fit_lifetime_maps,
    irf_convolved_decay,
)
from ._irf import clean_irf, estimate_irf_from_reference
from ._plots import (
    plot_calibration_fit_traces,
    plot_calibration_lifetime_summary,
    plot_calibration_shift_summary,
    plot_lifetime_histogram,
)

__all__ = [
    "Calibrator",
    "calibrate_file",
    "clean_irf",
    "estimate_channel_skew",
    "estimate_irf_from_reference",
    "estimate_peak_shift",
    "fit_decay",
    "fit_decay_to_irf",
    "fit_lifetime_maps",
    "irf_convolved_decay",
    "plot_calibration_fit_traces",
    "plot_calibration_lifetime_summary",
    "plot_calibration_shift_summary",
    "plot_lifetime_histogram",
]
