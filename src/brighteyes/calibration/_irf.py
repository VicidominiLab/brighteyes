# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/alignment.py at 821248e.
"""Clean an IRF and estimate one from a reference decay."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    SupportsFloat,
)

import numpy as np
import torch
from torch.fft import fftn

from ..common import (
    as_numpy,
    as_tensor,
    centroid,
    periodic_exponential_decay,
    richardson_lucy,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def _clean_trace(
    irf: ArrayLike, threshold: SupportsFloat = 0.3, window: SupportsFloat = 6
) -> np.ndarray:
    """
    Keep only the IRF samples around the thresholded centroid.

    `threshold` is interpreted in the same units as `irf`. Normalize the
    input first when using fractional thresholds such as `0.3`.
    `window` is expressed in histogram bins.
    """
    hist = as_numpy(irf, dtype=float)
    time = np.arange(hist.size, dtype=float)
    thresholded = np.where(hist > float(threshold), hist, 0.0)
    center = centroid(thresholded)
    cleaned = np.zeros_like(hist, dtype=float)
    if not np.isfinite(center):
        return cleaned

    keep = (time > center - float(window)) & (time < center + float(window))
    cleaned[keep] = hist[keep]
    return cleaned


def clean_irf(
    irf: ArrayLike,
    threshold: SupportsFloat = 0.3,
    window: SupportsFloat = 6,
    time_axis: int = 0,
    normalize: bool = False,
) -> np.ndarray:
    """Keep only the samples of each IRF trace around its thresholded centroid.

    Each trace along `time_axis` is cleaned on its own, so `irf` may be one
    trace or a stack of any shape. Samples above `threshold` give the centroid
    of a trace, and the samples closer to it than `window` bins keep their
    values while every other sample becomes 0. A trace with no sample above
    `threshold` becomes all zeros. A tensor, on any device, is copied to a
    NumPy array first.

    Parameters
    ----------
    threshold
        Level a sample must exceed to count toward the centroid, in the units
        of `irf`, or of the normalized trace when `normalize` is true.
    window
        Half-width, in bins, of the interval kept around the centroid.
    normalize
        Divide each trace by its finite positive maximum before cleaning, and
        return the normalized traces. A trace without one becomes all zeros.
    """
    irf_array = as_numpy(irf, dtype=float)
    moved = np.moveaxis(irf_array, time_axis, 0)
    flat = moved.reshape(moved.shape[0], -1)
    cleaned = np.empty_like(flat, dtype=float)

    for idx in range(flat.shape[1]):
        trace = flat[:, idx]
        if normalize:
            trace_max = np.nanmax(trace)
            if np.isfinite(trace_max) and trace_max > 0:
                trace = trace / trace_max
            else:
                trace = np.zeros_like(trace, dtype=float)
        cleaned[:, idx] = _clean_trace(trace, threshold=threshold, window=window)

    cleaned = cleaned.reshape(moved.shape)
    return np.moveaxis(cleaned, 0, time_axis)


def estimate_irf_from_reference(
    ref_data: ArrayLike,
    t: ArrayLike,
    C_R: SupportsFloat,
    tau_R: SupportsFloat,
    period: SupportsFloat,
    iterations: int = 30,
    eps: float = 1e-8,
    regularization: int = 3,
) -> torch.Tensor:
    """
    Estimate the IRF from a reference histogram.

    The reference is deconvolved by a periodic exponential decay with
    [`richardson_lucy`][brighteyes.common.richardson_lucy].

    Parameters
    ----------
    t
        Time axis in nanoseconds.
    C_R
        Amplitude of the reference decay model.
    tau_R
        Lifetime of the reference, in nanoseconds.
    period
        Excitation period in nanoseconds.
    """
    ref_hist = as_tensor(ref_data, dtype=torch.float64)
    t_ns = as_numpy(t, dtype=float)
    C_ref = float(C_R)
    tau_reference_ns = float(tau_R)
    period_ns = float(period)

    kernel = as_tensor(
        periodic_exponential_decay(
            t=t_ns, C=C_ref, tau=tau_reference_ns, period=period_ns
        )
    )

    # TODO: why is this cloned?
    kernel_t = kernel.clone().flip(0)

    kernel = fftn(kernel, dim=0)
    kernel_t = fftn(kernel_t, dim=0)

    y = torch.clamp(ref_hist, min=0)
    return richardson_lucy(y, kernel, kernel_t, iterations, eps, regularization)
