"""Compare the phasors with those the original packages computed."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brighteyes.common import irf_phase_correction, phasor, phasor_delay
from brighteyes.imaging.flism import (
    FlimData,
    corrected_global_phasor,
    global_phasor,
    laser_phasor,
)

from ..equivalence._inputs import (
    decay_histogram,
    flim_reference_stack,
    flim_stack,
    periodic_decay,
)

REFERENCE = Path(__file__).parents[1] / "data" / "phase2" / "phasors.npz"
PERIOD_NS = 25.0


@pytest.fixture
def reference() -> dict[str, np.ndarray]:
    """Return the arrays captured from the original packages."""
    with np.load(REFERENCE, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _assert_phasors(actual: Any, expected: np.ndarray) -> None:
    # rtol is about 10^4 times the last-bit changes a different order of
    # operations makes, so it admits those and still stops a real error
    np.testing.assert_allclose(np.asarray(actual), expected, rtol=1e-12, atol=1e-15)


def test_phasor_matches_the_original(reference: dict[str, np.ndarray]) -> None:
    """Reproduce the phasors of 1D, 2D and 3D histograms at thresholds 0 and 1."""
    zero_channel = int(reference["zero_channel"])
    stack_2d = flim_stack().sum((0, 1))
    stack_2d[:, zero_channel] = 0
    for name, histograms, time_axis in (
        ("1d", decay_histogram(), -1),
        ("2d", stack_2d, 0),
        ("3d", flim_stack().sum(-1), -1),
    ):
        for threshold in (0, 1):
            actual = phasor(histograms, threshold=threshold, time_axis=time_axis)
            expected = reference[f"calculate_phasor_{name}_threshold_{threshold}"]
            if name == "2d" and threshold == 0:
                # the original gave 0 for a channel of zero counts
                assert expected[zero_channel] == 0
                assert np.isnan(actual[zero_channel])
                actual = np.delete(actual, zero_channel)
                expected = np.delete(expected, zero_channel)
            _assert_phasors(actual, expected)


def test_irf_correction_matches_the_original(
    reference: dict[str, np.ndarray],
) -> None:
    """Reproduce the phase correction of a decay histogram."""
    _assert_phasors(
        irf_phase_correction(decay_histogram(), 256),
        reference["calculate_irf_correction"],
    )


def test_phasor_delay_matches_the_original(reference: dict[str, np.ndarray]) -> None:
    """Reproduce the phasor, phase and delay of a decay at harmonics 1 to 3."""
    decay = periodic_decay(tau_ns=2.5, delay_ns=6.0, counts=4000.0)[1]
    for harmonic in (1, 2, 3):
        phasor, phase, delay = phasor_delay(decay, PERIOD_NS, harmonic=harmonic)
        _assert_phasors(phasor, reference[f"phasor_delay_{harmonic}_phasor"])
        _assert_phasors(phase, reference[f"phasor_delay_{harmonic}_phase"])
        _assert_phasors(delay, reference[f"phasor_delay_{harmonic}_delay"])


def test_flim_data_matches_the_original(reference: dict[str, np.ndarray]) -> None:
    """Reproduce the summed histograms and the six phasors of FLISM's data record."""
    data = FlimData(
        freq_exc=40e6,
        data_hist=flim_stack().sum((0, 1)),
        data_hist_irf=flim_reference_stack().sum((0, 1)),
        data_laser_hist=flim_stack().sum((0, 1, 3)),
        data_laser_hist_irf=np.roll(flim_reference_stack().sum((0, 1, 3)), 3),
    )
    for name, histogram in (
        ("flim_data_hist", data.data_hist),
        ("flim_data_hist_irf", data.data_hist_irf),
        ("flim_data_laser_hist", data.data_laser_hist),
        ("flim_data_laser_hist_irf", data.data_laser_hist_irf),
    ):
        assert np.array_equal(histogram, reference[name])
    for name, phasors in (
        ("flim_global", global_phasor(data)),
        ("flim_global_irf", global_phasor(data, reference=True)),
        ("flim_laser", laser_phasor(data)),
        ("flim_laser_irf", laser_phasor(data, reference=True)),
        ("flim_corrected", corrected_global_phasor(data)),
        ("flim_corrected_irf", corrected_global_phasor(data, reference=True)),
    ):
        _assert_phasors(phasors, reference[name])
