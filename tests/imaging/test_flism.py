from pathlib import Path

import h5py
import numpy as np
import pytest

from brighteyes.common import phasor
from brighteyes.imaging.flism import write_pixel_phasors


def _stack() -> np.ndarray:
    return np.random.default_rng(0).poisson(20, size=(5, 7, 16, 3)).astype(float)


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
