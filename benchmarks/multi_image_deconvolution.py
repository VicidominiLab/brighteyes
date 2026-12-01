"""Time the Richardson-Lucy deconvolution of every detector channel at once."""

from typing import Final

import numpy as np
from _timing import time_call

from brighteyes.datasets import fetch
from brighteyes.imaging.deconvolution import richardson_lucy_multi_image

INPUTS: Final = ("tomm20-deconv3-raw-small", "tomm20-deconv3-psf-small")


def benchmark(device: str, repeat: int) -> list[float]:
    """Time `richardson_lucy_multi_image` on the packaged TOMM20 image, as the analysis notebook calls it.

    The PSF of each channel is the in-focus plane of the packaged PSFs. It
    runs on the CPU whatever `device` is.
    """
    with np.load(fetch("tomm20-deconv3-raw-small"), allow_pickle=False) as archive:
        image = archive["raw"][0, 0].sum(axis=-2)
    with np.load(fetch("tomm20-deconv3-psf-small"), allow_pickle=False) as archive:
        psf = archive["psf_ism"][1]
    return time_call(
        lambda: richardson_lucy_multi_image(psf, image, max_iter=5), repeat
    )
