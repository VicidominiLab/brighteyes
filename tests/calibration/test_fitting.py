from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
import torch
from scipy.special import xlogy

from brighteyes.calibration import (
    fit_decay_to_irf,
    fit_lifetime_maps,
    irf_convolved_decay,
)
from brighteyes.common import fit_batched

PERIOD = 25.0
TIME = np.arange(64) * PERIOD / 64
IRF = np.exp(-0.5 * ((TIME - 2.0) / 0.3) ** 2)


def _model(t: np.ndarray) -> Any:
    return irf_convolved_decay(t, 1.0, 0.0, 2.0, np.ones(len(t)), 25.0)


def _fit(t: np.ndarray) -> Any:
    return fit_decay_to_irf(t, np.ones(len(t)), np.ones(len(t)), 25.0)


def _maps(t: np.ndarray) -> Any:
    return fit_lifetime_maps(np.ones((1, 1, len(t))), np.ones(len(t)), t, 25.0)


def _image() -> np.ndarray:
    decay = irf_convolved_decay(TIME, 1.0, 0.0, 2.5, IRF, PERIOD)
    image = np.random.default_rng(0).poisson(2000 * decay, (3, 3, 64)).astype(float)
    image[0, 0] = 0
    image[1, 1] = np.nan
    return image


def _deviance(counts: np.ndarray, shift: float, lifetime: float, mode: str) -> float:
    model = irf_convolved_decay(TIME, 1.0, shift, lifetime, IRF, PERIOD, mode=mode)
    expected = counts.sum() * np.clip(model, 1e-12, None)
    return float(2.0 * (expected - counts + xlogy(counts, counts / expected)).sum())


@pytest.mark.parametrize(
    ("call", "name"),
    [
        (_model, "irf_convolved_decay"),
        (_fit, "fit_decay_to_irf"),
        (_maps, "fit_lifetime_maps"),
    ],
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


@pytest.mark.parametrize("fit_type", ["likelihood", "curve_fit_circular", "curve_fit"])
def test_fit_lifetime_maps_leaves_empty_and_nan_pixels_unfitted(fit_type: str) -> None:
    """Fit the lifetime of every pixel but those of no counts or NaN counts, which stay NaN."""
    maps = fit_lifetime_maps(
        _image(), IRF, TIME, PERIOD, fit_type=fit_type, device="cpu"
    )
    unfitted = np.zeros((3, 3), dtype=bool)
    unfitted[0, 0] = unfitted[1, 1] = True
    for name in ("dT", "tau", "dT_err", "tau_err"):
        np.testing.assert_array_equal(np.isnan(maps[name]), unfitted)
    # weights from the observed counts bias the lifetimes of the curve fits low
    np.testing.assert_allclose(maps["tau"][~unfitted], 2.5, rtol=0.1)


def test_fit_lifetime_maps_fits_a_free_amplitude_in_model_shift_mode() -> None:
    """Agree with fit_decay_to_irf within half its error when C is free and the model shifts."""
    image = _image()
    options: dict[str, Any] = {"initial_tau": 2.0, "mode": "model_shift"}
    maps = fit_lifetime_maps(
        image, IRF, TIME, PERIOD, force_C_normalized=False, device="cpu", **options
    )
    for y, x in np.argwhere(~np.isnan(maps["tau"])):
        expected, _ = fit_decay_to_irf(TIME, image[y, x], IRF, PERIOD, **options)
        np.testing.assert_array_less(
            np.abs(
                [maps[name][y, x] for name in ("C", "dT", "tau")]
                - expected["param_values"]
            ),
            0.5 * expected["param_errors"],
        )


def test_fit_lifetime_maps_fits_unconverged_pixels_with_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fit a pixel the batched fit leaves unconverged as fit_decay_to_irf fits it."""

    def unconverged(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        parameters, converged = fit_batched(*args, **kwargs)
        return parameters, torch.zeros_like(converged)

    monkeypatch.setattr("brighteyes.calibration._fitting.fit_batched", unconverged)
    image = _image()
    maps = fit_lifetime_maps(image, IRF, TIME, PERIOD, device="cpu")
    expected, _ = fit_decay_to_irf(
        TIME, image[2, 1], IRF, PERIOD, force_C_normalized=True
    )
    np.testing.assert_array_equal(
        [maps[name][2, 1] for name in ("C", "dT", "tau")], expected["param_values"]
    )


def test_fit_lifetime_maps_fits_the_pixels_in_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Give each batched fit at most one block of pixels and return the maps of one block."""
    image = _image()
    whole = fit_lifetime_maps(image, IRF, TIME, PERIOD, device="cpu")
    fits: list[int] = []

    def recorded(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        fits.append(len(args[2]))
        return fit_batched(*args, **kwargs)

    monkeypatch.setattr("brighteyes.calibration._fitting.fit_batched", recorded)
    monkeypatch.setattr("brighteyes.calibration._fitting._PIXELS_PER_BLOCK", 2)
    maps = fit_lifetime_maps(image, IRF, TIME, PERIOD, device="cpu")
    # each pixel is fitted from three starts
    assert max(fits) <= 3 * 2
    # TODO: review this tolerance once it is clear how far a fit may move with
    # the size of its batch. A fit leaves the batch when it stops, torch rounds
    # the last digit of some operations differently for a batch of another
    # size, and a fit can grow that to about 4e-9. Before fits left the batch,
    # the two results were equal.
    for name in ("C", "dT", "tau", "C_err", "dT_err", "tau_err"):
        np.testing.assert_allclose(
            maps[name], whole[name], rtol=1e-12, atol=1e-7, err_msg=name
        )


def test_fit_lifetime_maps_settles_the_lifetime_on_a_model_shift_corner() -> None:
    """Fit the lifetime of a model_shift fit that stops on a corner of the cost."""
    decay = irf_convolved_decay(TIME, 1.0, 0.3, 2.5, IRF, PERIOD, mode="model_shift")
    image = np.random.default_rng(0).poisson(200 * decay, (8, 8, 64)).astype(float)
    maps = fit_lifetime_maps(image, IRF, TIME, PERIOD, mode="model_shift", device="cpu")
    shift = maps["dT"]
    # with t starting at 0, the corners of model_shift sit half a bin from
    # each whole bin
    corners = np.argwhere(np.abs(shift - np.round(shift - 0.5) - 0.5) <= 1e-6)
    assert len(corners) > 0
    for y, x in corners:
        lifetime = maps["tau"][y, x]
        middle = _deviance(image[y, x], shift[y, x], lifetime, "model_shift")
        for factor in (1 - 1e-4, 1 + 1e-4):
            assert (
                _deviance(image[y, x], shift[y, x], factor * lifetime, "model_shift")
                > middle
            ), (y, x)


def test_fit_lifetime_maps_takes_the_shift_error_beside_a_model_shift_corner() -> None:
    """Give a model_shift fit that stops on a corner a shift error below one bin."""
    decay = irf_convolved_decay(TIME, 1.0, 0.3, 2.5, IRF, PERIOD, mode="model_shift")
    image = np.random.default_rng(0).poisson(200 * decay, (8, 8, 64)).astype(float)
    maps = fit_lifetime_maps(image, IRF, TIME, PERIOD, mode="model_shift", device="cpu")
    shift = maps["dT"]
    on_corner = np.abs(shift - np.round(shift - 0.5) - 0.5) <= 1e-6
    assert on_corner.any()
    # exactly on a corner the derivative in dT is zero, and an error taken
    # from it is hundreds of bins or more
    assert np.all(maps["dT_err"][on_corner] < 1.0)


def test_fit_lifetime_maps_fits_a_fit_stalled_on_a_corner_with_scipy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fit a pixel with SciPy when its batched fit stalls on a corner that is no minimum."""

    def stalled(*args: Any, **kwargs: Any) -> tuple[torch.Tensor, torch.Tensor]:
        parameters, converged = fit_batched(*args, **kwargs)
        # only the first fit frees dT, beside the lifetime
        if parameters.shape[-1] == 2:
            parameters[:, 0] = torch.round(parameters[:, 0])
        return parameters, torch.ones_like(converged)

    monkeypatch.setattr("brighteyes.calibration._fitting.fit_batched", stalled)
    decay = irf_convolved_decay(TIME, 1.0, 0.3, 2.5, IRF, PERIOD)
    image = np.random.default_rng(0).poisson(2000 * decay, (1, 1, 64)).astype(float)
    maps = fit_lifetime_maps(image, IRF, TIME, PERIOD, device="cpu")
    expected, _ = fit_decay_to_irf(
        TIME, image[0, 0], IRF, PERIOD, force_C_normalized=True
    )
    np.testing.assert_array_equal(
        [maps[name][0, 0] for name in ("C", "dT", "tau")], expected["param_values"]
    )
