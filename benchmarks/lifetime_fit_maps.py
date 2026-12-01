"""Time the lifetime fit of every pixel of an image."""

from typing import Final

import numpy as np
from _timing import time_call

from brighteyes.calibration import fit_lifetime_maps
from brighteyes.datasets import fetch

INPUTS: Final = ("ism-cell-small", "seeded decays")
PERIOD_NS: Final = 25.0
BINS: Final = 64


def benchmark(device: str, repeat: int) -> list[float]:
    """Time `fit_lifetime_maps` on decays of a 32 by 32 image, as a notebook fits them.

    The pixels hold Poisson decays of a 3 ns lifetime convolved with a
    Gaussian instrument response, scaled by the intensity of the packaged
    ISM image. The fit runs on the CPU whatever `device` is.
    """
    t = np.arange(BINS) * PERIOD_NS / BINS
    irf = np.exp(-0.5 * ((t - 2.0) / 0.3) ** 2)
    decay = np.fft.irfft(np.fft.rfft(irf) * np.fft.rfft(np.exp(-t / 3.0)), BINS)
    with np.load(fetch("ism-cell-small"), allow_pickle=False) as archive:
        image = archive["raw"].sum(axis=(0, 1, 4, 5))
    rate = image[..., None] * decay / decay.sum()
    data = np.random.default_rng(0).poisson(rate).astype(np.float64)
    return time_call(
        lambda: fit_lifetime_maps(
            data=data,
            irf=irf,
            t=t,
            period=PERIOD_NS,
            initial_tau=4.0,
            initial_dT=1.0,
            initial_C=1.0,
            mode="irf_shift",
            fit_type="likelihood",
            force_C_normalized=True,
            n_jobs=-1,
        ),
        repeat,
    )
