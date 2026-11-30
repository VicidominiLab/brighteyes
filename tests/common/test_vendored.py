from pathlib import Path

import numpy as np

from brighteyes.common._fitting import r2_score

VENDORED = Path(__file__).resolve().parents[1] / "data" / "vendored"


def test_r2_score_matches_scikit_learn() -> None:
    """Reproduce scikit-learn's R² score, including constant references."""
    with np.load(VENDORED / "r2_score.npz") as data:
        for i in range(5):
            assert (
                r2_score(data[f"true_{i}"], data[f"pred_{i}"]) == data[f"expected_{i}"]
            )
