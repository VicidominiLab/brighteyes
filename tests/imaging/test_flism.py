from pathlib import Path

import h5py
import numpy as np
import pytest

from brighteyes.common import phasor
from brighteyes.imaging.flism import (
    align_image,
    calibrate_phasor,
    find_irf_shifts,
    find_temporal_shifts,
    write_pixel_phasors,
)

BINS = 64


def _stack() -> np.ndarray:
    return np.random.default_rng(0).poisson(20, size=(5, 7, 16, 3)).astype(float)


def _decays(delays: np.ndarray) -> np.ndarray:
    """Return a (y, x, time, channel) stack of smooth periodic pulses, each delayed."""
    t = np.arange(BINS)[:, np.newaxis] - delays
    pulses = 100 * np.exp(5 * np.cos(2 * np.pi * (t - 20) / BINS)) + 1
    return np.broadcast_to(pulses, (2, 3, BINS, delays.size)).copy()


def test_flism_shift_finders_recover_known_shifts() -> None:
    """Return the shift that aligns each channel, within a hundredth of a bin."""
    delays = np.linspace(-0.45, 0.45, 25)
    data = _decays(delays)
    reference = _decays(np.zeros(25))
    against_channel_12 = find_temporal_shifts(data)
    against_reference = find_irf_shifts(reference, data)
    np.testing.assert_allclose(against_channel_12, delays[12] - delays, atol=0.01)
    np.testing.assert_allclose(against_reference, -delays, atol=0.01)
    # the linear interpolation of align_image blurs the pulses a little
    misaligned = np.abs(data - reference).max()
    assert (
        np.abs(align_image(data, against_reference) - reference).max() < misaligned / 5
    )
    for mode in ("Single channel", "Open confocal"):
        assert np.all(np.isfinite(calibrate_phasor(data, reference, processing=mode)))


@pytest.mark.parametrize("summed", [True, False])
def test_pixel_writer_takes_a_3d_stack(tmp_path: Path, summed: bool) -> None:
    """Write the phasor of each pixel of a 3D stack, or of a 4D one summed over channels."""
    stack = _stack()
    write_pixel_phasors(
        str(tmp_path / "sample.h5"), stack.sum(-1) if summed else stack, threshold=1
    )
    with h5py.File(tmp_path / "sample_phasors_matrix.h5") as handle:
        written = handle["h5_dataset_phasor_pix"][...]
    np.testing.assert_array_equal(written, phasor(stack.sum(-1), threshold=1))
