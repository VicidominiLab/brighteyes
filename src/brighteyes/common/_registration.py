# Origin: scikit-image/scikit-image, skimage/registration/_phase_cross_correlation.py at v0.26.0.
# SPDX-License-Identifier: BSD-3-Clause
# Copyright: 2009-2022 the scikit-image team. See LICENSE-scikit-image.
"""Subpixel registration of shifted images by cross-correlation."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from scipy.fft import fftfreq, fftn, ifftn

if TYPE_CHECKING:
    from numpy.typing import NDArray


def upsampled_dft(
    data: NDArray[Any],
    upsampled_region_size: np.floating[Any],
    upsample_factor: NDArray[np.floating[Any]],
    axis_offsets: NDArray[np.floating[Any]],
) -> NDArray[Any]:
    """Return the DFT of `data` upsampled in a small region, by matrix products.

    The result equals the region of size `upsampled_region_size` along each
    axis, starting at `axis_offsets`, of the Fourier transform of `data`
    zero-padded to `upsample_factor` times its size, without computing the
    padded transform.
    """
    im2pi = 1j * 2 * np.pi
    for n_items, ax_offset in list(zip(data.shape, axis_offsets, strict=True))[::-1]:
        kernel = (np.arange(upsampled_region_size) - ax_offset)[:, None] * fftfreq(
            n_items, upsample_factor
        )
        kernel = np.exp(-im2pi * kernel)
        # use kernel with same precision as the data
        kernel = kernel.astype(data.dtype, copy=False)
        data = np.tensordot(kernel, data, axes=(1, -1))
    return data


def compute_error(
    cross_correlation_max: np.complexfloating[Any, Any],
    src_amp: np.floating[Any],
    target_amp: np.floating[Any],
) -> float:
    """Return the translation-invariant normalized RMS error of two images.

    `cross_correlation_max` is the cross-correlation at its peak, and the
    amplitudes are the normalized average intensities of the two images.

    Warns
    -----
    UserWarning
        If either amplitude is zero, which makes the error undefined.
    """
    amp = src_amp * target_amp
    if amp == 0:
        warnings.warn(
            "Could not determine RMS error between images with the normalized "
            f"average intensities {src_amp!r} and {target_amp!r}. Either the "
            "reference or moving image may be empty.",
            UserWarning,
            stacklevel=3,
        )
    with np.errstate(invalid="ignore"):
        error = 1.0 - cross_correlation_max * cross_correlation_max.conj() / amp
    return float(np.sqrt(np.abs(error)))


def phase_cross_correlation(
    reference_image: NDArray[Any],
    moving_image: NDArray[Any],
    *,
    upsample_factor: int = 1,
    normalization: Literal["phase"] | None = "phase",
) -> tuple[NDArray[np.floating[Any]], float, float]:
    """Estimate the shift that registers `moving_image` onto `reference_image`.

    The peak of the cross-correlation, computed by FFT, gives the shift to the
    nearest pixel. With `upsample_factor` above 1, an upsampled DFT around
    that peak refines it to `1 / upsample_factor` of a pixel. The images may
    have any number of dimensions. Along with the shift, in pixels per axis,
    come the translation-invariant normalized RMS error between the images
    and their global phase difference, which is zero for non-negative images.

    Parameters
    ----------
    upsample_factor
        Images are registered to within `1 / upsample_factor` of a pixel.
    normalization
        `"phase"` normalizes the cross-power spectrum to unit amplitude, as
        phase correlation does; `None` leaves the cross-correlation
        unnormalized, which suits noisy images better.

    Raises
    ------
    ValueError
        If the images differ in shape, `normalization` is unknown, or the
        images contain NaN.
    """
    if reference_image.shape != moving_image.shape:
        raise ValueError("images must be same shape")

    src_freq = fftn(reference_image)
    target_freq = fftn(moving_image)

    # Whole-pixel shift - Compute cross-correlation by an IFFT
    shape = src_freq.shape
    image_product = src_freq * target_freq.conj()
    if normalization == "phase":
        eps = np.finfo(image_product.real.dtype).eps
        image_product /= np.maximum(np.abs(image_product), 100 * eps)
    elif normalization is not None:
        raise ValueError("normalization must be either phase or None")
    cross_correlation = ifftn(image_product)

    # Locate maximum
    maxima = np.unravel_index(
        np.argmax(np.abs(cross_correlation)), cross_correlation.shape
    )
    midpoint = np.array([np.trunc(axis_size / 2) for axis_size in shape])

    float_dtype = image_product.real.dtype

    shift = np.stack(maxima).astype(float_dtype, copy=False)
    shift[shift > midpoint] -= np.array(shape)[shift > midpoint]

    if upsample_factor == 1:
        src_amp = np.sum(np.real(src_freq * src_freq.conj()))
        src_amp /= src_freq.size
        target_amp = np.sum(np.real(target_freq * target_freq.conj()))
        target_amp /= target_freq.size
        CCmax = cross_correlation[maxima]
    # If upsampling > 1, then refine estimate with matrix multiply DFT
    else:
        # Initial shift estimate in upsampled grid
        factor = np.array(upsample_factor, dtype=float_dtype)
        shift = np.round(shift * factor) / factor
        # arithmetic on a 0-d array returns a NumPy scalar
        upsampled_region_size = cast("np.floating[Any]", np.ceil(factor * 1.5))
        # Center of output array at dftshift + 1
        dftshift = np.trunc(upsampled_region_size / 2.0)
        # Matrix multiply DFT around the current shift estimate
        sample_region_offset = dftshift - shift * factor
        cross_correlation = upsampled_dft(
            image_product.conj(),
            upsampled_region_size,
            factor,
            sample_region_offset,
        ).conj()
        # Locate maximum and map back to original pixel grid
        maxima = np.unravel_index(
            np.argmax(np.abs(cross_correlation)), cross_correlation.shape
        )
        CCmax = cross_correlation[maxima]

        upsampled_maxima = np.stack(maxima).astype(float_dtype, copy=False)
        upsampled_maxima -= dftshift

        shift += upsampled_maxima / factor

        src_amp = np.sum(np.real(src_freq * src_freq.conj()))
        target_amp = np.sum(np.real(target_freq * target_freq.conj()))

    # If its only one row or column the shift along that dimension has no
    # effect. We set to zero.
    for dim in range(src_freq.ndim):
        if shape[dim] == 1:
            shift[dim] = 0

    if np.isnan(CCmax) or np.isnan(src_amp) or np.isnan(target_amp):
        raise ValueError("NaN values found, please remove NaNs from your input data")

    return (
        shift,
        compute_error(CCmax, src_amp, target_amp),
        float(np.arctan2(CCmax.imag, CCmax.real)),
    )
