"""Time the resolution estimate of Fourier ring correlation."""

from typing import Final

import numpy as np
from _timing import time_call

from brighteyes.datasets import fetch
from brighteyes.imaging import frc

INPUTS: Final = ("tomm20-deconv3-raw-small",)


def benchmark(device: str, repeat: int) -> list[float]:
    """Time `frc.resolution` on two halves of the packaged TOMM20 image.

    The halves hold the even and the odd frames. The default LOWESS smoothing
    of the correlation curve takes most of the time. It runs on the CPU
    whatever `device` is.
    """
    with np.load(fetch("tomm20-deconv3-raw-small"), allow_pickle=False) as archive:
        frames = archive["raw"][0, 0].sum(axis=-1)
        pixel_size_nm = float(archive["pixel_size_um"]) * 1e3
    first = frames[..., 0::2].sum(axis=-1)
    second = frames[..., 1::2].sum(axis=-1)
    return time_call(lambda: frc.resolution(first, second, px=pixel_size_nm), repeat)
