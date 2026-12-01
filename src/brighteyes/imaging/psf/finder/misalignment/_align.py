# Origin: VicidominiLab/s2ISM, src/s2ism/misalignment.py at 10bb5fc.
"""Estimate and correct detector misalignment in point-spread functions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from brighteyes.common import fit_gaussian_2d
from brighteyes.imaging.apr import estimate_shift_vectors

from ..shift_vectors_minimizer import find_parameters, rotation_matrix

if TYPE_CHECKING:
    from brighteyes.imaging._types import Array

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def find_misalignment(
    dset: Array, pxpitch: float, mag: float, na: float, wl: float
) -> tuple[np.float64, np.float64]:
    """Estimate detector tip and tilt from a PSF dataset."""
    nch = int(np.sqrt(dset.shape[-1]))

    axis_to_sum = tuple(
        np.arange(dset.ndim - 1)
    )  # It automatically takes into account time, if present

    fingerprint: FloatArray = dset.sum(axis_to_sum).reshape(nch, nch)

    gauss = fit_gaussian_2d(fingerprint)

    if gauss is None:
        print("\n Warning: Fitting not successful. Using no tip and no tilt.\n")
        tip, tilt = np.zeros(2)
    else:
        scale = 2 * np.pi * na / wl
        pxsize = pxpitch / mag

        coords = -np.asarray([gauss[1], gauss[0]])

        shift, _ = estimate_shift_vectors(
            dset[5:-5, 5:-5], 50, dset.shape[-1] // 2, filter_sigma=1
        )
        _, rotation, mirroring = find_parameters(shift)

        if mirroring == -1:
            coords[1] *= -1

        rm = rotation_matrix(rotation)

        rot_coords = np.einsum("ij, j -> i", rm, coords)

        tip, tilt = rot_coords * pxsize * scale

    return tip, tilt


def realign_psf(psf: FloatArray) -> FloatArray:
    """Center the brightest pixel in a PSF stack."""
    nz, ny, nx, _ = psf.shape
    patch = psf[0].sum(-1)

    yc, xc = ny // 2, nx // 2  # integer center

    # Find coordinates of the brightest pixel
    peak_index = np.argmax(patch)
    y_peak, x_peak = np.unravel_index(peak_index, patch.shape)

    # Compute integer shift needed
    y_shift = yc - y_peak
    x_shift = xc - x_peak

    # Apply integer pixel shift using

    aligned_psf = np.empty_like(psf)

    for z in range(nz):
        aligned_psf[z] = np.roll(psf[z], shift=y_shift, axis=0)
        aligned_psf[z] = np.roll(aligned_psf[z], shift=x_shift, axis=1)

    return aligned_psf
