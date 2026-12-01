"""Time the s2ISM reconstruction of an in-focus and an out-of-focus plane."""

from typing import Final

import numpy as np
from _timing import time_call

from brighteyes.datasets import fetch
from brighteyes.imaging.s2ism import reconstruct_max_likelihood

INPUTS: Final = ("tomm20-deconv3-raw-small", "tomm20-deconv3-psf-small")


def benchmark(device: str, repeat: int) -> list[float]:
    """Time `reconstruct_max_likelihood` on the packaged TOMM20 image, as the deconvolution notebook calls it."""
    with np.load(fetch("tomm20-deconv3-raw-small"), allow_pickle=False) as archive:
        image = archive["raw"][0, 0].sum(axis=-2)
    with np.load(fetch("tomm20-deconv3-psf-small"), allow_pickle=False) as archive:
        psf = archive["psf_ism"]
    return time_call(
        lambda: reconstruct_max_likelihood(
            image, psf, max_iter=100, rep_to_save="all", device=device
        ),
        repeat,
    )
