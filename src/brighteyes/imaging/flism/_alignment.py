# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/tools_phasor.py at 85f0d96.
"""Temporal alignment of the channels of FLIM histograms."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import shift

from ...common import phase_cross_correlation

Array = NDArray[Any]
FloatArray = NDArray[np.float64]


def find_irf_shifts(data_reference: Array, data: Array) -> FloatArray:
    """Estimate per-channel temporal shifts against reference data."""
    data_hist_irf = data_reference.sum((0, 1))
    data_hist_input = data.sum((0, 1))
    nch = data_hist_irf.shape[-1]

    shift_vec = np.empty(nch)
    for i in range(nch):
        shift_vec[i], *_ = phase_cross_correlation(
            data_hist_irf[:, i],
            data_hist_input[:, i],
            upsample_factor=100,
            normalization=None,
        )

    return shift_vec


def find_temporal_shifts(data_4D: Array) -> FloatArray:
    """Estimate each channel's temporal shift against channel 12."""
    data_hist = data_4D.sum((0, 1))
    nch = data_hist.shape[-1]

    shift_vec = np.empty(nch)

    for i in range(nch):
        shift_vec[i], *_ = phase_cross_correlation(
            data_hist[:, 12], data_hist[:, i], upsample_factor=100, normalization=None
        )

    return shift_vec


def align_decays(data_4D: Array, shift_vec: Array) -> FloatArray:
    """Align decay histograms after summing spatial dimensions."""
    nch = data_4D.shape[-1]
    data_hist = data_4D.sum((0, 1))
    data_hist_shift = np.empty_like(data_hist)
    for i in range(nch):
        data_hist_shift[:, i] = shift(
            data_hist[:, i], shift_vec[i], order=1, mode="grid-wrap"
        )

    return cast("FloatArray", data_hist_shift)


def align_image(data_4D: Array, shift_vector: Array) -> Array:
    """Shift each channel's histograms by its temporal offset."""
    nch = data_4D.shape[-1]
    image_4D_aligned = np.empty_like(data_4D)
    shift_dset = np.zeros((data_4D.ndim - 1, nch))
    shift_dset[-1] = shift_vector

    for i in range(nch):
        image_4D_aligned[..., i] = shift(
            data_4D[..., i], shift_dset[:, i], order=1, mode="grid-wrap"
        )

    return image_4D_aligned
