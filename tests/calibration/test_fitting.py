from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from brighteyes.calibration import fit_decay_to_irf, irf_convolved_decay


def _model(t: np.ndarray) -> Any:
    return irf_convolved_decay(t, 1.0, 0.0, 2.0, np.ones(len(t)), 25.0)


def _fit(t: np.ndarray) -> Any:
    return fit_decay_to_irf(t, np.ones(len(t)), np.ones(len(t)), 25.0)


@pytest.mark.parametrize(
    ("call", "name"),
    [(_model, "irf_convolved_decay"), (_fit, "fit_decay_to_irf")],
)
@pytest.mark.parametrize(
    "t", [np.array([0.0]), np.array([0.0, 1.0, 4.0])], ids=["one", "uneven"]
)
def test_time_axis_errors_name_the_function(
    call: Callable[[np.ndarray], Any], name: str, t: np.ndarray
) -> None:
    """Name the called function when the time axis is too short or uneven."""
    with pytest.raises(ValueError, match=f"^{name} requires"):
        call(t)
