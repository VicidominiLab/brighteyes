"""Check the figures of calibration results."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from brighteyes.plotting import plot_calibration_shift_summary


def test_shift_summary_reads_an_old_table() -> None:
    """Draw only the delay correction, with its own error bars, for an old table."""
    channels = np.arange(5)
    skew = np.linspace(-1.0, 1.0, 5)
    delay = np.linspace(-0.2, 0.2, 5)
    delay_error = np.array([0.01, 0.02, 0.03, 0.04, 0.05])
    table = {
        "index": channels,
        "channel_skew_bins": skew,
        "channel_skew_err_bins": np.full(5, 0.1),
        "delay_correction_ns": delay,
        "delay_correction_err_ns": delay_error,
    }

    figure, (shift_axes, delay_axes) = plot_calibration_shift_summary(table)
    try:
        (series,) = delay_axes.containers
        line, _, (bars,) = series.lines
        np.testing.assert_array_equal(line.get_xydata(), np.c_[channels, delay])
        half_lengths = [np.ptp(segment[:, 1]) / 2 for segment in bars.get_segments()]
        np.testing.assert_allclose(half_lengths, delay_error)
        np.testing.assert_array_equal(
            shift_axes.containers[0].lines[0].get_ydata(), skew
        )
    finally:
        plt.close(figure)


def test_shift_summary_refuses_a_fitted_delay_it_cannot_read() -> None:
    """Raise `ValueError` for a fitted delay that is not a number."""
    table = {
        "channel": np.arange(3),
        "channel_skew": np.zeros(3),
        "channel_skew_err": np.full(3, 0.1),
        "delay_correction_ns": np.zeros(3),
        "delay_correction_err_ns": np.full(3, 0.01),
        "fitted_delay_ns": np.array(["0.1", "n/a", "0.3"]),
        "fitted_delay_err_ns": np.full(3, 0.02),
    }

    try:
        with pytest.raises(ValueError, match="n/a"):
            plot_calibration_shift_summary(table)
    finally:
        plt.close("all")
