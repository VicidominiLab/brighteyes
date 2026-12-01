# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Deconv_lib.py at d799720.
"""Image deconvolution algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import convolve

from ...common import pad_spatial, unpad_spatial

if TYPE_CHECKING:
    from .._types import Array


def richardson_lucy_multi_image(
    h: Array,
    i: Array,
    bkg: Array | None = None,
    max_iter: int = 50,
    pad: int | None = None,
    epsilon: float | None = None,
    reg: float = 0,
    out: str = "last",
) -> Array | None:
    """Run Richardson-Lucy deconvolution on multiple images."""
    if pad is not None:
        h = pad_spatial(h, pad)
        i = pad_spatial(i, pad)

    if out == "all":
        sz = [max_iter] + list(i.shape[:-1])
        obj_all = np.empty(sz)

    if bkg is None:
        bkg = np.zeros(i.shape)

    N = i.shape[-1]

    if epsilon is None:
        epsilon = np.finfo(float).eps

    h = h / np.sum(h)  # PSF normalization

    axis_to_flip = range(len(i.shape) - 1)
    hT = np.flip(h, axis=tuple(axis_to_flip))

    obj = np.ones(list(i.shape[:-1]))  # Initialization

    k = 0
    print("Multi-image deconvolution:")
    while k < max_iter:
        tmp = 0

        for n in range(N):
            with np.errstate(invalid="ignore", divide="ignore"):
                conv = convolve(obj, h[..., n], mode="same") + bkg[..., n]
                A = np.where(conv < epsilon, 0, i[..., n] / conv)
                B = convolve(A, hT[..., n], mode="same")
                tmp += B

        obj = obj * tmp / (1 + reg * obj)  # * s[n]

        if out == "all":
            obj_all[k] = obj.copy()

        k += 1

    if pad is not None:
        if out == "last":
            obj = unpad_spatial(obj, pad)
        elif out == "all":
            obj_all = obj_all[:, pad:-pad, pad:-pad, ...]

    if out == "last":
        return obj
    elif out == "all":
        return obj_all
    return None
