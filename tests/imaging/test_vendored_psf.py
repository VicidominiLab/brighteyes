from pathlib import Path

import numpy as np

from brighteyes.imaging.psf.sim._polygon import polygon

VENDORED = Path(__file__).resolve().parents[1] / "data" / "vendored"


def test_polygon_matches_scikit_image() -> None:
    """Fill the same pixels as scikit-image, including a hexagon larger than its array."""
    with np.load(VENDORED / "polygon.npz") as data:
        for i in range(3):
            shape = data[f"shape_{i}"]
            rr, cc = polygon(
                data[f"rows_{i}"], data[f"cols_{i}"], (int(shape[0]), int(shape[1]))
            )
            assert np.array_equal(rr, data[f"rr_{i}"])
            assert np.array_equal(cc, data[f"cc_{i}"])
