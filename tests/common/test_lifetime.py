import warnings

import numpy as np
import pytest
import torch

from brighteyes.calibration import fit_decay
from brighteyes.common import (
    decay_end_index,
    estimate_lifetime_from_circular_mean,
    estimate_lifetime_from_decay_window,
    estimate_lifetime_from_log_fit,
    irf_phase_correction,
    phasor,
    phasor_map,
)

from ..equivalence._inputs import periodic_decay

PERIOD_NS = 25.0


@pytest.mark.parametrize("mode", ["log", "circmean", "birfi"])
def test_flism_and_calibration_share_one_lifetime_estimator(mode: str) -> None:
    """Give the reference lifetime of a calibration fit with the shared estimator."""
    t, reference = periodic_decay(
        tau_ns=2.0, delay_ns=3.0, bins=256, counts=200000.0, seed=1
    )
    data = periodic_decay(tau_ns=2.5, delay_ns=6.0, bins=256, counts=40000.0)[1]
    dt_ns = PERIOD_NS / t.size
    match mode:
        case "log":
            expected = estimate_lifetime_from_log_fit(
                reference, t, dt_ns, t.size, PERIOD_NS
            )[0]
        case "circmean":
            expected = estimate_lifetime_from_circular_mean(
                reference,
                t0_ns=(int(np.argmax(reference)) + 0.5) * dt_ns,
                repetition_rate_MHz=1e3 / PERIOD_NS,
            )
        case "birfi":
            expected = estimate_lifetime_from_decay_window(t, reference)
    result = fit_decay(t, data, PERIOD_NS, ref=reference, tau_ref=mode)
    assert result["tau_ref"] == expected


def _birfi_end(
    data: torch.Tensor,
    channel: int,
    dy: torch.Tensor,
    t0: int,
    persistence: int,
    threshold: float,
) -> int:
    # the end search of Birfi.find_t0_t1 before it was shared
    y_range = data.max(dim=0).values - data.min(dim=0).values
    t1 = len(dy) - 1
    for i in range(t0 + 1, len(dy) - persistence):
        avg_diff = dy[i : i + persistence].mean()
        amplitude = torch.clamp(
            data[i + persistence, channel] - data[..., channel].min(), 0
        ).item()
        if avg_diff > 0 and amplitude > threshold * y_range[channel].item():
            t1 = i
            break
    return t1


def _calibration_end(
    y_2d: np.ndarray,
    channel: int,
    dy: np.ndarray,
    t0: int,
    persistence: int,
    threshold: float,
) -> int:
    # the end search of estimate_lifetime_from_birfi before it was shared
    y_min = np.min(y_2d, axis=0)
    y_range = np.max(y_2d, axis=0) - y_min
    n_time = int(y_2d.shape[0])
    t1 = n_time - 1
    for idx in range(t0 + 1, n_time - persistence):
        avg_diff = np.mean(dy[idx : idx + persistence, channel])
        amplitude = max(y_2d[idx + persistence, channel] - y_min[channel], 0.0)
        if avg_diff > 0.0 and amplitude > threshold * y_range[channel]:
            t1 = idx
            break
    return t1


def _decays() -> tuple[np.ndarray, np.ndarray]:
    # the second channel's slopes average exactly zero over the first windows
    # after its minimum, and its values reach exactly the threshold before
    # they pass it
    y = np.zeros((20, 3))
    y[:, 0] = periodic_decay(tau_ns=2.0, delay_ns=3.0, bins=20, counts=4000.0)[1]
    y[:, 1] = [100, 60, 30, 10, 0, 0, 0, 5, 5, 5, 5, 5, 9, 20, 40, 60, 80, 90, 95, 99]
    y[:, 2] = np.linspace(100.0, 0.0, 20)
    dy = np.asarray(np.gradient(y, axis=0))
    dy[4:9, 1] = [-1.0, 1.0, -1.0, 1.0, 0.0]
    return y, dy


def test_decay_end_index_matches_both_loops() -> None:
    """Find the end of each decay window where the BIRFI and calibration loops did."""
    y, dy = _decays()
    data = torch.as_tensor(y, dtype=torch.float32)
    slopes = torch.as_tensor(dy, dtype=torch.float32)
    y_range = np.max(y, axis=0) - np.min(y, axis=0)
    data_range = data.max(dim=0).values - data.min(dim=0).values
    for channel in range(y.shape[1]):
        t0 = int(np.argmin(dy[:, channel]))
        for persistence, threshold in ((3, 0.05), (5, 0.05), (2, 0.0)):
            assert decay_end_index(
                y[:, channel],
                dy[:, channel],
                t0,
                persistence,
                threshold,
                y_range[channel],
            ) == _calibration_end(y, channel, dy, t0, persistence, threshold)
            assert decay_end_index(
                data[:, channel],
                slopes[:, channel],
                t0,
                persistence,
                threshold,
                data_range[channel].item(),
            ) == _birfi_end(
                data, channel, slopes[:, channel], t0, persistence, threshold
            )


def test_phasor_takes_a_time_axis_first_stack() -> None:
    """Give a (time, channel) stack the phasors of its transpose, NaN for no counts."""
    stack = np.random.default_rng(0).poisson(20.0, size=(16, 4)).astype(float)
    stack[:, 2] = 0
    phasors = phasor(stack, threshold=1, time_axis=0)
    assert np.array_equal(phasors, phasor(stack.T, threshold=1), equal_nan=True)
    assert np.isnan(phasors[2])


def test_phasor_map_gives_a_3d_stack_one_complex_phasor_per_pixel() -> None:
    """Return a (y, x) array with real and imaginary parts for a (y, x, time) stack."""
    stack = np.random.default_rng(0).poisson(20.0, size=(3, 4, 16)).astype(float)
    phasors = phasor_map(stack)
    assert phasors.shape == (3, 4)
    assert np.all(phasors.imag != 0)


def test_irf_phase_correction_reads_a_time_first_stack() -> None:
    """Correct each channel of a (time, channel) IRF stack, passed as a list too."""
    stack = np.random.default_rng(0).poisson(20.0, size=(16, 3))
    stack[:, 1] = 0
    expected = [irf_phase_correction(stack[:, c].astype(float), 16) for c in range(3)]
    for histograms in (stack, stack.tolist()):
        np.testing.assert_array_equal(irf_phase_correction(histograms, 16), expected)


def test_phasor_of_zero_counts_is_nan_without_a_warning() -> None:
    """Give NaN for a histogram of zero counts in every shape, and 0-d for one."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        single = phasor(np.zeros(8))
        channels = phasor(np.zeros((8, 3)), time_axis=0)
        image = phasor(np.zeros((2, 2, 8)))
    assert single.shape == ()
    assert np.isnan(single)
    assert np.isnan(channels).all()
    assert np.isnan(image).all()
