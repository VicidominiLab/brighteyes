"""Time the phasor of every pixel of a lifetime image."""

from typing import Final

import numpy as np
from _timing import time_call

from brighteyes.common import phasor_map
from brighteyes.datasets import fetch

INPUTS: Final = ("tomm20-deconv3-raw-small", "seeded decays")
BINS: Final = 64


def benchmark(device: str, repeat: int) -> list[float]:
    """Time `phasor_map` on Poisson decays scaled by the packaged TOMM20 image.

    The stack has the `(repetition, z, y, x, time)` axes of a lifetime image
    with the detector channels summed. It runs on the CPU whatever `device`
    is.
    """
    with np.load(fetch("tomm20-deconv3-raw-small"), allow_pickle=False) as archive:
        image = archive["raw"].sum(axis=(4, 5))
    decay = np.exp(-np.arange(BINS) / 16.0)
    rate = image[..., None] * decay / decay.sum()
    stack = np.random.default_rng(0).poisson(rate).astype(np.float64)
    return time_call(lambda: phasor_map(stack), repeat)
