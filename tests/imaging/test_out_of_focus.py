"""Check the search for the out-of-focus plane of a PSF stack."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from brighteyes.imaging.psf import sim
from brighteyes.imaging.psf.finder.psf_estimator import find_out_of_focus


def _moving_spot() -> np.ndarray:
    y, x = np.mgrid[:9, :9] - 4
    offsets = [0, 1, 2, 3, 2, 1]
    planes = [np.exp(-((x - offset) ** 2 + y**2) / 2) for offset in offsets]
    return np.stack(planes)[..., np.newaxis]


@pytest.mark.parametrize(
    ("mode", "extremum"), [("Pearson", np.argmin), ("KL", np.argmax)]
)
def test_out_of_focus_returns_its_curve(
    mode: str, extremum: Callable[[Any], Any]
) -> None:
    """Return the curve over the planes, with the chosen depth at its extremum."""
    grid = sim.GridParameters()
    grid.Nz = 6
    grid.pxsizez = 50.0
    stack = _moving_spot()

    depth, _, curve = find_out_of_focus(grid, [stack, stack, stack], mode=mode)

    assert curve.shape == (6,)
    assert depth == extremum(curve) * grid.pxsizez
