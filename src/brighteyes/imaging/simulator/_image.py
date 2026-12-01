# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/simulation/simulator.py at d799720.
"""Noisy image simulation from sample phantoms and PSFs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import convolve

Array = NDArray[Any]


@dataclass(frozen=True, eq=False)
class SimulatedImage:
    """The images that `simulate_image` produced.

    Attributes
    ----------
    ground_truth
        The phantom scaled by the signal.
    clean
        The ground truth blurred by the PSF, without noise.
    noisy
        A Poisson draw of the clean image.
    """

    ground_truth: Array
    clean: Array
    noisy: Array


def simulate_image(
    phantom: Array,
    psf: Array,
    signal: ArrayLike = 1,
    z_projection: bool = False,
) -> SimulatedImage:
    """Blur a phantom with a PSF and draw Poisson noise on the result.

    The phantom is scaled by `signal`, a scalar or one value per plane of a 3D
    phantom, then convolved with each channel of `psf`, which holds the
    channels on its last axis when it has one more axis than the phantom. With
    `z_projection`, each plane of a 3D phantom is convolved with the matching
    plane of the PSF and the planes are summed. The noise comes from
    `numpy.random.poisson`, so seeding NumPy's global generator repeats it.

    Raises
    ------
    Exception
        If the PSF has fewer axes than the phantom, or `signal` more than one.
    """
    ground_truth = _ground_truth(phantom, np.array(signal))
    clean = _blur(ground_truth, phantom, psf, z_projection)
    return SimulatedImage(ground_truth, clean, _add_poisson_noise(clean))


def _ground_truth(phantom: Array, signal: Array) -> Array:
    """Return the phantom scaled by the signal."""
    if np.ndim(signal) == 1:
        return cast("Array", np.einsum("i..., i -> i...", phantom, signal))
    elif np.ndim(signal) == 0:
        return phantom * signal
    else:
        raise Exception("The signal should be a scalar or a 1D array.")  # noqa: TRY002


def _blur(gt: Array, phantom: Array, psf: Array, z_projection: bool) -> Array:
    """Convolve the ground truth with the point spread function."""
    num_ch = np.ndim(psf) - np.ndim(phantom)
    sz = psf.shape

    clean_image = np.empty(gt.shape + (psf.shape[-1],))

    if num_ch == 1:
        if np.ndim(phantom) == 3 and z_projection is True:
            for z in range(sz[0]):
                for c in range(sz[-1]):
                    clean_image[z, ..., c] = convolve(
                        gt[z], psf[z, ..., c], mode="same"
                    )
            clean_image = clean_image.sum(0)
        else:
            for c in range(sz[-1]):
                clean_image[..., c] = convolve(gt, psf[..., c], mode="same")
    elif num_ch == 0:
        if np.ndim(phantom) == 3 and z_projection is True:
            for z in range(sz[0]):
                clean_image = convolve(gt[z], psf[z], mode="same")
            clean_image = clean_image.sum(0)
        else:
            clean_image = convolve(gt, psf, mode="same")
    else:
        raise Exception("The PSF has less dimensions than the phantom.")  # noqa: TRY002

    clean_image[clean_image < 0] = 0
    return clean_image


def _add_poisson_noise(clean: Array) -> Array:
    """Draw a Poisson-noise image from the clean image."""
    return cast("Array", np.random.poisson(clean))
