"""Time the blind estimate of the instrument response."""

from typing import Final

import numpy as np
from _timing import time_call

from brighteyes.datasets import fetch
from brighteyes.imaging.birfi import birfi

INPUTS: Final = ("birfi-small",)


def benchmark(device: str, repeat: int) -> list[float]:
    """Time `birfi` on the packaged decays, with the settings of its simulation notebook."""
    with np.load(fetch("birfi-small"), allow_pickle=False) as archive:
        decays = archive["decays"]
        dt = float(archive["time"][1] - archive["time"][0])
    return time_call(
        lambda: birfi(
            decays,
            dt,
            device,
            lr=5e-2,
            steps=2000,
            rl_iterations=100,
            regularization=3,
        ),
        repeat,
    )
