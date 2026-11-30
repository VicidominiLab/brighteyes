"""Array utilities used by image-scanning microscopy."""

# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Tools_lib.py at d799720.
from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.linalg import inv
from scipy.special import kl_div as kullback_leibler
from scipy.special import rel_entr

if TYPE_CHECKING:
    from numpy.typing import NDArray

    Array = NDArray[np.generic]
    FloatArray = NDArray[np.float64]


def sigmoid(R: FloatArray, T: float, S: float) -> FloatArray:
    """Return a circularly symmetric sigmoid."""
    return 1 / (1 + np.exp((R - T) / S))


def fingerprint(dset: Array, volumetric: bool = False) -> Array:
    """Sum detector channels into a spatial fingerprint."""
    N = int(np.sqrt(dset.shape[-1]))

    if volumetric == True:
        Nz = dset.shape[0]
        f = np.empty((Nz, N * N))
        axis = tuple(range(1, dset.ndim - 1))
        f = np.sum(dset, axis=axis)
        f = f.reshape(Nz, N, N)
    else:
        axis = tuple(range(dset.ndim - 1))
        f = np.sum(dset, axis=axis)
        f = f.reshape(N, N)
    return cast("np.ndarray", f)


def kl_divergence(
    ground_truth: Array,
    reconstruction: Array,
    remove_inf: bool = True,
    intensity_offset: bool = False,
    normalize_entries: bool = False,
) -> Array:
    """Calculate divergence for each reconstruction iteration."""
    kl_div = kullback_leibler if intensity_offset else rel_entr

    if normalize_entries is True:
        norm_gt = ground_truth.sum()
        norm_data = reconstruction.sum(axis=(-1, -2))

        gt = ground_truth.copy()
        gt = np.divide(ground_truth, norm_gt, out=gt, where=(norm_gt > 0))

        data = np.moveaxis(reconstruction, 0, -1).copy()
        data = np.divide(data, norm_data, out=data, where=(norm_data > 0))
        data = np.moveaxis(data, -1, 0)
    else:
        gt = ground_truth
        data = reconstruction

    n_iter = reconstruction.shape[0]
    kl = np.empty(n_iter)

    for n in range(n_iter):
        kl_iter = kl_div(gt, data[n])
        if remove_inf is True:
            kl_iter[np.isposinf(kl_iter)] = 0
        kl[n] = kl_iter.sum(axis=(-2, -1))

    return kl


def GaussMultVar(X: FloatArray, Y: FloatArray, M1: FloatArray, M2: FloatArray) -> Array:
    """Evaluate a two-dimensional multivariate Gaussian."""
    S = np.asarray([X, Y])
    S = np.moveaxis(S, 0, 2) - M1

    A = inv(M2)

    B = np.einsum("ij, lmj -> ilm", A, S)
    C = np.einsum("ijk, kij -> ij", S, B)

    g = np.exp(-0.5 * C)

    return cast("np.ndarray", g)
