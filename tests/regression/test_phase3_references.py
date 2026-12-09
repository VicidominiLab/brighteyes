"""Compare BrightEyes results with frozen results of the original packages.

The tests cover the lifetime fit maps, the phasor map and both phasor writers,
the shifted channel sums, FLISM's IRF estimate and the multi-image
deconvolution.
"""

from collections.abc import Callable
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from scipy.special import xlogy

from brighteyes.calibration import fit_lifetime_maps, irf_convolved_decay
from brighteyes.common import phasor_map, sum_shifted_channels
from brighteyes.imaging.deconvolution import richardson_lucy_multi_image
from brighteyes.imaging.flism import (
    estimate_irf,
    write_channel_phasors,
    write_pixel_phasors,
)

REFERENCES = Path(__file__).parents[1] / "data" / "phase3"
FIT_TYPES = ("likelihood", "curve_fit_circular", "curve_fit")
FIT_MAPS = ("C", "dT", "tau", "C_err", "dT_err", "tau_err")
PHASOR_SETTINGS = ((1, 1), (0, 2))


def _reference(name: str) -> dict[str, np.ndarray]:
    with np.load(REFERENCES / f"{name}.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def _cost(
    fit_type: str,
    counts: np.ndarray,
    parameters: tuple[float, float, float],
    reference: dict[str, np.ndarray],
) -> float:
    """Return the sum of squared residuals that `fit_type` minimises for one pixel."""
    amplitude, shift, lifetime = parameters
    period = float(reference["period"])
    model = amplitude * irf_convolved_decay(
        reference["t"], amplitude, shift, lifetime, reference["irf"], period
    )
    total = counts.sum()
    if fit_type == "likelihood":
        expected = total * np.clip(model, 1e-12, None)
        deviance = expected - counts + xlogy(counts, counts / expected)
        return float(2.0 * np.maximum(deviance, 0.0).sum())
    sigma = np.sqrt(np.clip(counts, 1.0, None)) / total
    return float((((np.clip(model, 0.0, None) - counts / total) / sigma) ** 2).sum())


def test_fit_lifetime_maps_matches_the_original(
    reference_arrays: Callable[..., None],
) -> None:
    """Reproduce the maps of each fit type, with NaN at pixels of no or NaN counts."""
    reference = _reference("fit-maps")
    for fit_type in FIT_TYPES:
        maps = fit_lifetime_maps(
            reference["data"],
            reference["irf"],
            reference["t"],
            float(reference["period"]),
            initial_tau=4.0,
            initial_dT=1.0,
            initial_C=1.0,
            mode="irf_shift",
            fit_type=fit_type,
            force_C_normalized=True,
        )
        expected = {name: reference[f"{fit_type}/{name}"] for name in FIT_MAPS}
        # the fit holds C at 1 and gives it no error, so both stay exact
        for name in ("C", "C_err"):
            reference_arrays(
                maps[name], expected[name], f"phase3/fit-maps/{fit_type}/{name}"
            )
        for name in ("dT", "tau", "dT_err", "tau_err"):
            np.testing.assert_array_equal(
                np.isnan(maps[name]), np.isnan(expected[name]), err_msg=name
            )
        fitted = ~np.isnan(expected["tau"])
        # the batched fit stops at a tighter tolerance than SciPy and does not
        # take its steps, so the parameters agree only within a tolerance: half
        # the reference's own error for the likelihood fit, whose errors are
        # wide at low counts, and 1e-4 relative for the curve fits
        outside = np.zeros_like(fitted)
        for name in ("dT", "tau"):
            limit = (
                0.5 * expected[f"{name}_err"]
                if fit_type == "likelihood"
                else 1e-4 * np.abs(expected[name])
            )
            outside |= fitted & (np.abs(maps[name] - expected[name]) > limit)
        # a pixel outside its tolerance stopped in another minimum of the cost,
        # which passes when it fits the counts better than the original did
        worse = {
            (int(y), int(x))
            for y, x in np.argwhere(outside)
            if _cost(
                fit_type,
                reference["data"][y, x],
                (maps["C"][y, x], maps["dT"][y, x], maps["tau"][y, x]),
                reference,
            )
            >= _cost(
                fit_type,
                reference["data"][y, x],
                (expected["C"][y, x], expected["dT"][y, x], expected["tau"][y, x]),
                reference,
            )
        }
        assert not worse, sorted(worse)
        # an error describes the point its fit stopped at, so it is compared only
        # where both fits stopped at the same point: parameters within 1e-4
        # relative and dT clear of a whole bin, where the cost has a corner and
        # the error comes from the slope on one side of it, which differs between
        # the two fits; there the errors agree within 1e-3 relative, which leaves
        # room for the 1e-4 by which the parameters may differ
        same_point = fitted.copy()
        for name in ("dT", "tau"):
            same_point &= np.abs(maps[name] - expected[name]) <= 1e-4 * np.abs(
                expected[name]
            )
        for shift in (maps["dT"], expected["dT"]):
            same_point &= np.abs(shift - np.round(shift)) > 1e-3
        for name in ("dT_err", "tau_err"):
            np.testing.assert_allclose(
                maps[name][same_point],
                expected[name][same_point],
                rtol=1e-3,
                err_msg=name,
            )
            errors = maps[name][fitted]
            assert np.all(np.isfinite(errors) & (errors > 0)), name


def test_fit_lifetime_maps_finds_the_lower_minimum_beside_a_model_shift_corner() -> (
    None
):
    """Fit pixel (9, 1) to the minimum left of dT -0.5, where the original stops."""
    reference = _reference("fit-maps")
    maps = fit_lifetime_maps(
        reference["data"][9:10, 1:2],
        reference["irf"],
        reference["t"],
        float(reference["period"]),
        initial_tau=4.0,
        initial_dT=1.0,
        initial_C=1.0,
        mode="model_shift",
        fit_type="curve_fit",
        force_C_normalized=True,
        device="cpu",
    )
    # the cost of this pixel peaks on the corner at dT -0.5 and has a second,
    # higher minimum at dT -0.457 and a lifetime of 1.491
    np.testing.assert_allclose(maps["dT"][0, 0], -0.52908, atol=1e-3)
    np.testing.assert_allclose(maps["tau"][0, 0], 1.51485, atol=1e-3)


@pytest.mark.parametrize(("threshold", "harmonic"), PHASOR_SETTINGS)
def test_phasor_maps_match_the_original(
    threshold: int,
    harmonic: int,
    reference_arrays: Callable[..., None],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reproduce the phasor map and both phasor files, including empty and NaN pixels."""
    reference = _reference("phasor-map")
    stack = reference["stack"]
    key = f"threshold_{threshold}_harmonic_{harmonic}"
    # the original's phasor map kept the real part of each phasor, repeated
    # along the time axis, so the map is compared with the original's pixel
    # phasors, which are the complex phasors of the same channel sum
    reference_arrays(
        phasor_map(stack.sum(axis=-1)[None], threshold, harmonic),
        reference[f"pixel_phasors/{key}"][None],
        f"phase3/phasor-map/{key}",
    )
    monkeypatch.chdir(tmp_path)
    write_channel_phasors(stack, threshold, harmonic, phasor_data_size=10)
    with h5py.File("dataset_of_phasor_per_channel", "r") as handle:
        reference_arrays(
            handle["h5_dataset_p"][()],
            reference[f"channel_phasors/{key}"],
            f"phase3/channel-phasors/{key}",
        )
    write_pixel_phasors(
        "sample.h5", stack, threshold, harmonic, phasor_pix_data_size=10
    )
    with h5py.File("sample_phasors_matrix.h5", "r") as handle:
        reference_arrays(
            handle["h5_dataset_phasor_pix"][()],
            reference[f"pixel_phasors/{key}"],
            f"phase3/pixel-phasors/{key}",
        )


def test_sum_shifted_channels_matches_the_original(
    reference_arrays: Callable[..., None],
) -> None:
    """Reproduce the shifted channel sums with every axis kept and with the image summed."""
    reference = _reference("shifted-channels")
    data, shifts = reference["data"], reference["shifts"]
    reference_arrays(
        sum_shifted_channels(data, shifts, axis=(), device="cpu"),
        reference["every_axis"],
        "phase3/shifted-channels/every-axis",
    )
    reference_arrays(
        sum_shifted_channels(data, shifts, reverse_shifts=False, device="cpu"),
        reference["summed_image"],
        "phase3/shifted-channels/summed-image",
    )


def test_estimate_irf_matches_the_original(
    reference_arrays: Callable[..., None],
) -> None:
    """Reproduce the IRF estimate with the default settings and with 30 unfiltered iterations."""
    reference = _reference("flism-irf")
    decay, t = torch.from_numpy(reference["reference"]), reference["t"]
    reference_arrays(
        estimate_irf(decay, t, 1.0, 2.5, 25.0).numpy(),
        reference["default"],
        "phase3/flism-irf/default",
    )
    reference_arrays(
        estimate_irf(decay, t, 1.0, 2.5, 25.0, iterations=30, regularization=1).numpy(),
        reference["plain"],
        "phase3/flism-irf/plain",
    )


def test_richardson_lucy_multi_image_matches_the_original(
    reference_arrays: Callable[..., None],
) -> None:
    """Reproduce 10 iterations of the multi-image deconvolution."""
    reference = _reference("multi-image-deconvolution")
    reference_arrays(
        richardson_lucy_multi_image(
            reference["psf"], reference["image"], max_iter=10, device="cpu"
        ),
        reference["deconvolved"],
        "phase3/multi-image-deconvolution",
    )
