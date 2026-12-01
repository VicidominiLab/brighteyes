"""Check the search for the out-of-focus plane of a PSF stack."""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from brighteyes.imaging.psf import GridParameters, find_out_of_focus_plane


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
    grid = GridParameters()
    grid.plane_count = 6
    grid.plane_spacing = 50.0
    stack = _moving_spot()

    depth, _, curve = find_out_of_focus_plane(
        grid=grid, input_psf=[stack, stack, stack], mode=mode
    )

    assert curve.shape == (6,)
    assert depth == extremum(curve) * grid.plane_spacing
