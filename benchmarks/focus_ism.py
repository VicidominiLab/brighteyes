"""Time the focusISM separation of focused signal and background."""

from typing import Final

import numpy as np
from _timing import time_call

from brighteyes.datasets import fetch
from brighteyes.imaging.focus_ism import focus_ism

INPUTS: Final = ("tomm20-deconv3-raw-small",)


def benchmark(device: str, repeat: int) -> list[float]:
    """Time `focus_ism` on the packaged TOMM20 image, as the deconvolution notebook calls it.

    The central half of the image calibrates the width of the focused signal.
    The fit runs on the CPU whatever `device` is.
    """
    with np.load(fetch("tomm20-deconv3-raw-small"), allow_pickle=False) as archive:
        image = archive["raw"][0, 0].sum(axis=-2)
    size = image.shape[0]
    calibration = image[size // 4 : -size // 4 + 1, size // 4 : -size // 4 + 1, :]
    return time_call(
        lambda: focus_ism(
            image,
            sigma_B_bound=None,
            threshold=0,
            apr=True,
            calibration=calibration,
            sum_results=True,
            parallelize=False,
        ),
        repeat,
    )
