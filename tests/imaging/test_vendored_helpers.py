from pathlib import Path

import numpy as np
import torch

from brighteyes.imaging.extraction.focus_ism._r2 import r2_score
from brighteyes.imaging.psf.sim._rotate import rotate_nearest

VENDORED = Path(__file__).resolve().parents[1] / "data" / "vendored"


def test_r2_score_matches_scikit_learn() -> None:
    """Reproduce scikit-learn's R2 score, including constant references."""
    with np.load(VENDORED / "r2_score.npz") as data:
        for i in range(5):
            assert (
                r2_score(data[f"true_{i}"], data[f"pred_{i}"]) == data[f"expected_{i}"]
            )


def test_rotate_nearest_matches_torchvision() -> None:
    """Reproduce torchvision's nearest-neighbour rotation at each captured angle."""
    with np.load(VENDORED / "rotate.npz") as data:
        image = torch.from_numpy(data["image"])
        for i, angle in enumerate(data["angles"]):
            expected = torch.from_numpy(data[f"expected_{i}"])
            assert torch.equal(rotate_nearest(image, float(angle)), expected)
