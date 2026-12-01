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

from brighteyes.calibration import fit_lifetime_maps
from brighteyes.common import phasor_map, sum_shifted_channels
from brighteyes.imaging.deconvolution import richardson_lucy_multi_image
from brighteyes.imaging.flism import (
    estimate_irf,
    write_channel_phasors,
    write_pixel_phasors,
)

REFERENCES = Path(__file__).parents[1] / "data" / "phase3"
FIT_TYPES = ("likelihood", "curve_fit_circular", "curve_fit")
PHASOR_SETTINGS = ((1, 1), (0, 2))


def _reference(name: str) -> dict[str, np.ndarray]:
    with np.load(REFERENCES / f"{name}.npz", allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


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
        for name in ("C", "dT", "tau", "C_err", "dT_err", "tau_err"):
            reference_arrays(
                maps[name],
                reference[f"{fit_type}/{name}"],
                f"phase3/fit-maps/{fit_type}/{name}",
            )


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
    # like the original, phasor_map stores each complex phasor in a float array,
    # which keeps only the real part and warns
    with pytest.warns(np.exceptions.ComplexWarning):
        phasors = phasor_map(stack.sum(axis=-1)[None], threshold, harmonic)
    reference_arrays(
        phasors,
        reference[f"phasor_map/{key}"],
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
        richardson_lucy_multi_image(reference["psf"], reference["image"], max_iter=10),
        reference["deconvolved"],
        "phase3/multi-image-deconvolution",
    )
