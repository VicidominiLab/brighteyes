from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import scipy.optimize
import torch

from brighteyes.common import fit_batched
from brighteyes.imaging.focus_ism import fit_pixel, focus_ism, two_gaussian_model

CURVE_FIT = scipy.optimize.curve_fit

# the photon counts of a micro-image whose cost has two minima at a width bound
# of 2.4: the start at 4 * sigma_A ends on a flat background, and the start at
# the bound ends there, at a cost lower by 4e-4 relative
TWO_MINIMA = np.array(
    [
        [5, 7, 7, 7, 7],
        [3, 16, 20, 9, 4],
        [8, 16, 20, 24, 9],
        [5, 19, 20, 18, 5],
        [3, 6, 8, 3, 5],
    ],
    dtype=np.float64,
).ravel()


def _micro_image() -> np.ndarray:
    axis = np.linspace(-2, 2, 5)
    x, y = np.meshgrid(axis, axis)
    return (40 * np.exp(-(x**2 + y**2) / 2) + 3).ravel()


def _two_gaussians(total: float, weight: float, width: float) -> np.ndarray:
    axis = np.linspace(-2, 2, 5)
    x, y = np.meshgrid(axis, axis)
    xdata = np.vstack((x.ravel(), y.ravel()))
    return total * two_gaussian_model(xdata, 1.2, weight, width)


def _image() -> tuple[np.ndarray, np.ndarray]:
    image = np.stack(
        [_two_gaussians(100.0 + 10 * i, 0.1 + 0.04 * i, 6.0) for i in range(20)]
    ).reshape(5, 4, 25)
    return image, np.tile(_two_gaussians(1000.0, 0.0, 6.0), (3, 3, 1))


def _unconverged(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
    parameters, converged = fit_batched(*args, **kwargs)
    return parameters, torch.zeros_like(converged)


def _fail(
    error: type[Exception], pixel: np.ndarray | None = None
) -> Callable[..., Any]:
    def curve_fit(f: Any, xdata: Any, ydata: Any, *args: Any, **kwargs: Any) -> Any:
        if pixel is None or np.allclose(ydata, pixel / pixel.sum()):
            raise error("the fit did not converge")
        return CURVE_FIT(f, xdata, ydata, *args, **kwargs)

    return curve_fit


def test_fit_pixel_recovers_the_two_gaussians() -> None:
    """Recover the weight and width of the background of an exact two-Gaussian pixel."""
    pixel = _two_gaussians(500.0, 0.3, 5.0)
    background, signal, width, r2 = fit_pixel(pixel, 1.2, device="cpu")
    np.testing.assert_allclose(
        (background.sum(), signal.sum(), width), (150.0, 350.0, 5.0), rtol=1e-8
    )
    np.testing.assert_allclose(background + signal, pixel, rtol=1e-8)
    assert r2 == pytest.approx(1.0, abs=1e-12)
    background, signal, _, _ = fit_pixel(pixel, 1.2, sigma_B=5.0, device="cpu")
    np.testing.assert_allclose(background.sum(), 150.0, rtol=1e-8)


def test_fit_pixel_accepts_a_view_with_negative_strides() -> None:
    """Split a reversed view of a micro-image as its copy is split."""
    pixel = _two_gaussians(500.0, 0.3, 5.0)
    for split, copy_split in zip(
        fit_pixel(pixel[::-1], 1.2, device="cpu"),
        fit_pixel(pixel[::-1].copy(), 1.2, device="cpu"),
        strict=True,
    ):
        np.testing.assert_array_equal(split, copy_split)


def test_fit_keeps_the_start_that_ends_at_the_lower_cost() -> None:
    """Keep the split from the width bound where it costs less than the usual start's."""
    _, signal, width, _ = fit_pixel(TWO_MINIMA, 1.2, 2.4, device="cpu")
    assert width == pytest.approx(2.4, rel=1e-12)
    image, calibration = _image()
    image[1:4, 1] = TWO_MINIMA
    focused, _, _ = focus_ism(
        image, calibration=calibration, apr=False, sum_results=False, device="cpu"
    )
    np.testing.assert_allclose(focused[1:4, 1], np.tile(signal, (3, 1)), rtol=1e-12)


@pytest.mark.parametrize("sigma_B", [None, 5.0])
def test_unconverged_fit_is_fitted_with_scipy(
    monkeypatch: pytest.MonkeyPatch, sigma_B: float | None
) -> None:
    """Split a pixel whose batched fit does not converge by SciPy's fit instead."""
    monkeypatch.setattr("brighteyes.imaging.focus_ism._focus.fit_batched", _unconverged)
    pixel = _two_gaussians(500.0, 0.3, 5.0)
    background, signal, width, _ = fit_pixel(pixel, 1.2, sigma_B=sigma_B, device="cpu")
    np.testing.assert_allclose(
        (background.sum(), signal.sum(), width), (150.0, 350.0, 5.0), rtol=1e-5
    )


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
@pytest.mark.parametrize("sigma_B", [None, 2.0])
def test_failed_fit_returns_the_pixel_counts(
    monkeypatch: pytest.MonkeyPatch, error: type[Exception], sigma_B: float | None
) -> None:
    """Return the pixel's counts as background when neither fit succeeds."""
    monkeypatch.setattr("brighteyes.imaging.focus_ism._focus.fit_batched", _unconverged)
    monkeypatch.setattr("scipy.optimize.curve_fit", _fail(error))
    pixel = _micro_image()
    background, signal, width, r2 = fit_pixel(pixel, 1.2, sigma_B=sigma_B, device="cpu")
    np.testing.assert_array_equal(background, pixel)
    np.testing.assert_array_equal(signal, np.zeros(pixel.shape))
    assert (width, r2) == (0, 0)


def test_failed_fit_keeps_a_programming_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise an error of SciPy's fit that is neither a failure to converge nor bad input."""
    monkeypatch.setattr("brighteyes.imaging.focus_ism._focus.fit_batched", _unconverged)
    monkeypatch.setattr("scipy.optimize.curve_fit", _fail(TypeError))
    with pytest.raises(TypeError):
        fit_pixel(_micro_image(), 1.2, device="cpu")


def test_width_bound_above_the_start_raises() -> None:
    """Raise ValueError for a width bound above the width the free fit starts from."""
    with pytest.raises(ValueError, match="sigma_B_bound"):
        fit_pixel(_micro_image(), 1.2, sigma_B_bound=6.0, device="cpu")


def test_fixed_width_fit_returns_the_given_width() -> None:
    """Return the background width passed in, and 0 below the threshold."""
    pixel = _micro_image()
    assert fit_pixel(pixel, 1.2, sigma_B=2.5, device="cpu")[2] == 2.5
    assert fit_pixel(pixel, 1.2, sigma_B=2.5, threshold=1e9, device="cpu")[2] == 0


def test_focus_ism_returns_unfitted_pixels_as_background(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Keep the counts of empty, NaN and failed pixels as background, with no signal."""
    image, calibration = _image()
    image[0, 0] = 0
    image[0, 1, 3] = np.nan
    # every pixel goes to SciPy, whose fit fails for pixel (0, 2) only
    monkeypatch.setattr("brighteyes.imaging.focus_ism._focus.fit_batched", _unconverged)
    monkeypatch.setattr("scipy.optimize.curve_fit", _fail(RuntimeError, image[0, 2]))
    signal, background, _ = focus_ism(
        image, calibration=calibration, apr=False, sum_results=False, device="cpu"
    )
    unfitted = np.zeros((5, 4), dtype=bool)
    unfitted[0, :3] = True
    np.testing.assert_array_equal(signal[unfitted], 0)
    np.testing.assert_array_equal(background[unfitted], image[unfitted])
    assert (signal[~unfitted].sum(axis=-1) > 0).all()
    np.testing.assert_allclose(
        (background + signal)[~unfitted].sum(axis=-1),
        image[~unfitted].sum(axis=-1),
        rtol=1e-12,
    )


def test_focus_ism_fits_blocks_of_pixels_as_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Split every pixel the same way when the pixels are fitted in blocks."""
    image, calibration = _image()
    whole = focus_ism(
        image, calibration=calibration, apr=False, sum_results=False, device="cpu"
    )
    # 18 of the 20 pixels in blocks of 3, and the last 2 in a block of their own
    monkeypatch.setattr("brighteyes.imaging.focus_ism._focus._PIXELS_PER_BLOCK", 3)
    blocks = focus_ism(
        image, calibration=calibration, apr=False, sum_results=False, device="cpu"
    )
    for split, block_split in zip(whole, blocks, strict=True):
        np.testing.assert_allclose(block_split, split, rtol=1e-12)


def test_focus_ism_and_fit_pixel_fit_on_the_given_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise RuntimeError when asked for a GPU that torch does not find."""
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    image, calibration = _image()
    with pytest.raises(RuntimeError):
        fit_pixel(image[1, 1], 1.2, device="gpu")
    with pytest.raises(RuntimeError):
        focus_ism(image, calibration=calibration, apr=False, device="gpu")
