# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Tools_lib.py at d799720.
"""Divergence between a ground truth and its reconstructions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.special import kl_div as kullback_leibler
from scipy.special import rel_entr

if TYPE_CHECKING:
    from numpy.typing import NDArray

    Array = NDArray[np.generic]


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
