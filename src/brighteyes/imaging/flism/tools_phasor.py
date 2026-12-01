# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/tools_phasor.py at 85f0d96.
"""Phasor utilities and lifetime estimators."""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING, Any, cast

import h5py
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.ndimage import shift
from torch.fft import fftn

from ...common import (
    centered_periodic_exponential,
    phase_cross_correlation,
    phasor,
    phasor_to_polar,
    polar_to_complex,
    richardson_lucy,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

Array = NDArray[Any]
FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

__all__ = [
    "align_decays",
    "align_image",
    "calculate_phasor_on_img_ch",
    "calculate_phasor_on_img_pixels",
    "calibrate_phasor",
    "estimate_irf",
    "find_shifts_irf_data",
    "find_temporal_shifts",
    "phasor_h5",
    "richardson_lucy_deconvolution",
]


def richardson_lucy_deconvolution(
    ref_data: Any,
    t: ArrayLike,
    C_R: float,
    tau_R: float,
    T: float,
    iterations: int = 30,
    eps: float = 1e-8,
    regularization: int = 3,
) -> Any:
    """Estimate the instrument response with Richardson-Lucy deconvolution."""
    if not torch.is_tensor(ref_data):
        ref_data = torch.as_tensor(ref_data)

    ref_data = ref_data.to(dtype=torch.float64)
    kernel = torch.as_tensor(
        centered_periodic_exponential(t, C_R, tau_R, T),
        dtype=ref_data.dtype,
        device=ref_data.device,
    )
    kernel_t = kernel.flip(0)

    kernel_fft = fftn(kernel, dim=0)
    kernel_t_fft = fftn(kernel_t, dim=0)
    y = torch.clamp(ref_data, min=0)
    return richardson_lucy(y, kernel_fft, kernel_t_fft, iterations, eps, regularization)


def estimate_irf(
    ref_data: Any,
    t: ArrayLike,
    C_R: float,
    tau: float,
    period: float,
    iterations: int = 300,
    eps: float = 1e-8,
    regularization: int = 3,
) -> Any:
    """Estimate an instrument response with the default fit settings."""
    return richardson_lucy_deconvolution(
        ref_data,
        t,
        C_R,
        tau,
        period,
        iterations=iterations,
        eps=eps,
        regularization=regularization,
    )


def calculate_phasor_on_img_ch(
    data_input: Array,
    threshold: float = 1,
    harmonic: int = 1,
    phasor_data_size: int = 100,
) -> None:
    """Write per-channel phasors to an HDF5 file."""
    x_dim, y_dim, channel_dim = (
        data_input.shape[0],
        data_input.shape[1],
        data_input.shape[3],
    )
    with h5py.File("dataset_of_phasor_per_channel", "w") as fi:
        h5_dim = (x_dim, y_dim, channel_dim)
        h5_dataset_p = fi.create_dataset(
            "h5_dataset_p", shape=h5_dim, dtype=np.complex128
        )

        for x_start in range(0, x_dim, phasor_data_size):
            for y_start in range(0, y_dim, phasor_data_size):
                x_stop = min(x_start + phasor_data_size, x_dim)
                y_stop = min(y_start + phasor_data_size, y_dim)

                slice_term_p = np.s_[x_start:x_stop, y_start:y_stop, :, :]
                sub_image_p = data_input[slice_term_p]

                aligned_phasor = np.zeros(
                    sub_image_p.shape[:-2] + (sub_image_p.shape[-1],),
                    dtype=np.complex128,
                )

                for cc in np.arange(sub_image_p.shape[-1]):
                    for yy in np.arange(sub_image_p.shape[-4]):
                        for xx in np.arange(sub_image_p.shape[-3]):
                            aligned_phasor[yy, xx, cc] = phasor(
                                sub_image_p[yy, xx, :, cc], threshold, harmonic
                            )
                h5_dataset_p[x_start:x_stop, y_start:y_stop, :] = aligned_phasor
    fi.close()


def phasor_h5(data_path: str, data_input: Array, harmonic: int = 1) -> Any:
    """Write a pixel phasor matrix to an HDF5 file."""
    data_input_shape = data_input.shape
    if len(data_input_shape) == 4:
        data_input_3d = np.sum(data_input, axis=-1)
    else:
        data_input_3d = data_input.copy()

    directory, filename = os.path.split(data_path)
    filename = os.path.splitext(filename)[0]
    new_filename = filename + "_phasors_matrix.h5"
    new_file_path = os.path.join(directory, new_filename)
    if len(data_input_shape) < 3:
        raise ValueError("data_input must have 3 or more dimensions")
    elif len(data_input_shape) >= 6:
        raise ValueError("use calculate_phasor_on_img_ch() instead")

    with h5py.File(new_file_path, "w") as fil:
        x_dim, y_dim = data_input_3d.shape[0], data_input_3d.shape[1]
        h5_dim = (x_dim, y_dim)
        h5_dataset_phasor_pix = fil.create_dataset(
            "h5_dataset_phasor_pix", shape=h5_dim, dtype=np.complex128
        )

        h5_dataset_phasor_pix[:, :] = phasor(data_input_3d[:, :, :], threshold=harmonic)
        return h5_dataset_phasor_pix


def calculate_phasor_on_img_pixels(
    data_path: str,
    data_input: Array,
    threshold: float = 1,
    harmonic: int = 1,
    phasor_pix_data_size: int = 100,
) -> None:
    """Write pixel phasors to an HDF5 file."""
    data_input_3d = np.sum(data_input, axis=-1)
    data_input_shape = data_input_3d.shape

    directory, filename = os.path.split(data_path)
    filename = os.path.splitext(filename)[0]
    new_filename = filename + "_phasors_matrix.h5"
    new_file_path = os.path.join(directory, new_filename)
    if len(data_input_shape) < 3:
        raise ValueError("data_input must have 3 or more dimensions")
    elif len(data_input_shape) >= 6:
        raise ValueError("use calculate_phasor_on_img_ch() instead")

    with h5py.File(new_file_path, "w") as fil:
        x_dim, y_dim = data_input_3d.shape[0], data_input_3d.shape[1]
        h5_dim = (x_dim, y_dim)
        h5_dataset_phasor_pix = fil.create_dataset(
            "h5_dataset_phasor_pix", shape=h5_dim, dtype=np.complex128
        )

        for x_start in range(0, x_dim, phasor_pix_data_size):
            for y_start in range(0, y_dim, phasor_pix_data_size):
                x_stop = min(x_start + phasor_pix_data_size, x_dim)
                y_stop = min(y_start + phasor_pix_data_size, y_dim)

                slice_term_pix = np.s_[x_start:x_stop, y_start:y_stop, :]
                sub_image_pix = data_input_3d[slice_term_pix]

                aligned_phasor_pix = np.zeros(
                    sub_image_pix.shape[:-1], dtype=np.complex128
                )

                for yyy in np.arange(sub_image_pix.shape[-3]):
                    for xxx in np.arange(sub_image_pix.shape[-2]):
                        aligned_phasor_pix[yyy, xxx] = phasor(
                            sub_image_pix[yyy, xxx, :], threshold, harmonic
                        )
                h5_dataset_phasor_pix[x_start:x_stop, y_start:y_stop] = (
                    aligned_phasor_pix
                )
    fil.close()


def find_shifts_irf_data(data_reference: Array, data: Array) -> FloatArray:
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


def calibrate_phasor(
    data: Array,
    data_reference: Array,
    ch: int = 12,
    tau_m_reference: float = 2.5 * 10**-9,
    tau_phi_reference: float = 2.5 * 10**-9,
    laser_MHz: float = 40,
    h: int = 1,
    processing: str = "Open confocal",
) -> Any:
    """Correct measured phasors using a reference image."""
    if processing == "Single channel":
        shift_vec = find_shifts_irf_data(data_reference, data)
        data_aligned = align_image(data, shift_vec)

        data_hist_irf = data_reference.sum((0, 1))
        phasor_calibration = np.zeros(data_hist_irf.shape[-1], dtype=complex)

        for i in range(data_hist_irf.shape[-1]):
            phasor_calibration[i] = phasor(data_hist_irf[:, i])

        nch = data_hist_irf.shape[-1]
        m_phi_calibration = np.zeros((nch, 2))
        for i in range(nch):
            m_phi_calibration[i] = phasor_to_polar(
                np.real(phasor_calibration[i]), np.imag(phasor_calibration[i])
            )

        laser_Hz = laser_MHz * 1e6
        k = 1 / (2 * np.pi * laser_Hz * h)
        phi_ref = math.atan2(tau_phi_reference, k)
        m_irf = 1
        phi_irf: Any
        if np.real(phasor_calibration[12]) < 0 and np.imag(phasor_calibration[12]) > 0:
            phi_irf = -(np.abs(m_phi_calibration[:, 1] - phi_ref))

        if np.real(phasor_calibration[12]) > 0 and np.imag(phasor_calibration[12]) > 0:
            phi_irf = -(np.abs(m_phi_calibration[:, 1] - phi_ref))

        if np.real(phasor_calibration[12]) > 0 and np.imag(phasor_calibration[12]) < 0:
            phi_irf = np.abs(m_phi_calibration[:, 1] - phi_ref)

        if np.real(phasor_calibration[12]) < 0 and np.imag(phasor_calibration[12]) < 0:
            phi_irf = np.abs(m_phi_calibration[:, 1] - phi_ref)

        phasor_irf = np.zeros((nch), dtype=complex)
        for i in range(nch):
            phasor_irf[i] = polar_to_complex(m_irf, phi_irf[i])

        phasor_data_pixels = phasor(data_aligned[:, :, :, ch])
        phasor_corrected = phasor_data_pixels / phasor_irf[ch]
        return phasor_corrected

    if processing == "Open confocal":
        shift_vec = find_shifts_irf_data(data_reference, data)
        data_aligned = align_image(data, shift_vec)
        shift_vec_reference = find_temporal_shifts(data_reference)
        data_aligned_reference = align_image(data_reference, shift_vec_reference)
        shift_vec_interchannel = find_temporal_shifts(data_aligned)
        data_aligned_final = align_image(data_aligned, shift_vec_interchannel)

        data_hist_irf_shift_sum = data_aligned_reference.sum((0, 1, -1))
        phasor_calibration_sum = cast("complex", phasor(data_hist_irf_shift_sum))
        m_phi_calibration_sum = phasor_to_polar(
            np.real(phasor_calibration_sum), np.imag(phasor_calibration_sum)
        )
        laser_Hz = laser_MHz * 1e6
        k = 1 / (2 * np.pi * laser_Hz * h)
        phi_ref = math.atan2(tau_phi_reference, k)
        m_irf_sum = 1

        phi_irf_sum: Any
        if np.real(phasor_calibration_sum) < 0 and np.imag(phasor_calibration_sum) > 0:
            phi_irf_sum = -(np.abs(m_phi_calibration_sum[-1] - phi_ref))

        if np.real(phasor_calibration_sum) > 0 and np.imag(phasor_calibration_sum) > 0:
            phi_irf_sum = -(np.abs(m_phi_calibration_sum[-1] - phi_ref))

        if np.real(phasor_calibration_sum) > 0 and np.imag(phasor_calibration_sum) < 0:
            phi_irf_sum = np.abs(m_phi_calibration_sum[-1] - phi_ref)

        if np.real(phasor_calibration_sum) < 0 and np.imag(phasor_calibration_sum) < 0:
            phi_irf_sum = np.abs(m_phi_calibration_sum[-1] - phi_ref)

        phasor_irf_sum = polar_to_complex(m_irf_sum, phi_irf_sum)

        data_aligned_3D = np.sum(data_aligned_final, axis=-1)

        phasor_pixels_aligned = phasor(data_aligned_3D)
        phasor_corrected_pix_aligned = phasor_pixels_aligned / phasor_irf_sum
        return phasor_corrected_pix_aligned
