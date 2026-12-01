# Origin: VicidominiLab/s2ISM, src/s2ism/misalignment.py at 10bb5fc.
"""Estimate and correct detector misalignment in point-spread functions."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from ...common import fit_gaussian_2d
from .._fingerprint import fingerprint
from ._shift_vectors import _detector_geometry, rotation_matrix

if TYPE_CHECKING:
    from brighteyes.imaging._types import Array

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def estimate_misalignment(
    dset: Array, pxpitch: float, mag: float, na: float, wl: float
) -> tuple[np.float64, np.float64]:
    """Estimate detector tip and tilt from a PSF dataset."""
    gauss = fit_gaussian_2d(cast("FloatArray", fingerprint(dset)))

    if gauss is None:
        print("\n Warning: Fitting not successful. Using no tip and no tilt.\n")
        tip, tilt = np.zeros(2)
    else:
        scale = 2 * np.pi * na / wl
        pxsize = pxpitch / mag

        coords = -np.asarray([gauss[1], gauss[0]])

        _, rotation, mirroring = _detector_geometry(dset)

        if mirroring == -1:
            coords[1] *= -1

        rm = rotation_matrix(rotation)

        rot_coords = np.einsum("ij, j -> i", rm, coords)

        tip, tilt = rot_coords * pxsize * scale

    return tip, tilt


def center_psf(psf: FloatArray) -> FloatArray:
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
