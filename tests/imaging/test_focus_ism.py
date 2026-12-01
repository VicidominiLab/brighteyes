from typing import Any

import numpy as np
import pytest

from brighteyes.imaging.focus_ism import fit_pixel


def _micro_image() -> np.ndarray:
    axis = np.linspace(-2, 2, 5)
    x, y = np.meshgrid(axis, axis)
    return (40 * np.exp(-(x**2 + y**2) / 2) + 3).ravel()


def _fail(error: type[Exception]) -> Any:
    def curve_fit(*args: Any, **kwargs: Any) -> Any:
        raise error("the fit did not converge")

    return curve_fit


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
@pytest.mark.parametrize("sigma_B", [None, 2.0])
def test_failed_fit_returns_the_pixel_counts(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception], sigma_B: float | None
) -> None:
    """Return the pixel's counts as background when either fit fails."""
    monkeypatch.setattr("scipy.optimize.curve_fit", _fail(error))
    pixel = _micro_image()
    background, signal, width, r2 = fit_pixel(pixel, 1.2, sigma_B=sigma_B)
    np.testing.assert_array_equal(background, pixel)
    assert background.sum() == pixel.sum()
    np.testing.assert_array_equal(signal, np.zeros(pixel.shape))
    assert (width, r2) == (0, 0)


def test_failed_fit_keeps_a_programming_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise an error of the fit that is neither a failure to converge nor bad input."""
    monkeypatch.setattr("scipy.optimize.curve_fit", _fail(TypeError))
    with pytest.raises(TypeError):
        fit_pixel(_micro_image(), 1.2)


def test_width_bound_above_the_start_raises() -> None:
    """Raise ValueError for a width bound above the width the free fit starts from."""
    with pytest.raises(ValueError, match="sigma_B_bound"):
        fit_pixel(_micro_image(), 1.2, sigma_B_bound=6.0)


def test_fixed_width_fit_returns_the_given_width() -> None:
    """Return the background width passed in, and 0 below the threshold."""
    pixel = _micro_image()
    assert fit_pixel(pixel, 1.2, sigma_B=2.5)[2] == 2.5
    assert fit_pixel(pixel, 1.2, sigma_B=2.5, threshold=1e9)[2] == 0
