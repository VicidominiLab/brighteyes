from pathlib import Path

import numpy as np
import torch

from brighteyes.common._arrays import rotate_nearest
from brighteyes.common._fitting import r2_score
from brighteyes.common._registration import phase_cross_correlation
from brighteyes.common._signal import gaussian_blur, lowess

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


def test_phase_cross_correlation_matches_scikit_image() -> None:
    """Reproduce scikit-image's upsampled registration of a 2D and a 1D pair."""
    with np.load(VENDORED / "phase_cross_correlation.npz") as data:
        for name in ("2d", "1d"):
            shift, error, phasediff = phase_cross_correlation(
                data[f"reference_{name}"],
                data[f"moving_{name}"],
                upsample_factor=100,
                normalization=None,
            )
            assert np.array_equal(shift, data[f"shift_{name}"])
            # both come from a near-cancelling subtraction, so their last
            # digits follow the CPU's FFT summation order
            np.testing.assert_allclose(error, data[f"error_{name}"], rtol=1e-8)
            np.testing.assert_allclose(phasediff, data[f"phasediff_{name}"], rtol=1e-8)


def test_gaussian_blur_matches_scikit_image() -> None:
    """Reproduce scikit-image's blur of a float64 and a uint16 channel stack."""
    with np.load(VENDORED / "gaussian.npz") as data:
        for name in ("float", "uint16"):
            blurred = gaussian_blur(data[f"image_{name}"], 1.5, channel_axis=-1)
            assert np.array_equal(blurred, data[f"expected_{name}"])
            assert blurred.dtype == data[f"expected_{name}"].dtype


def test_gaussian_blur_converts_float16_and_bool() -> None:
    """Blur a float16 image as float32 and a boolean image as float64."""
    rng = np.random.default_rng(0)
    half = rng.normal(size=(16, 16, 4)).astype(np.float16)
    mask = rng.random((16, 16, 4)) > 0.5
    for image, dtype in ((half, np.float32), (mask, np.float64)):
        blurred = gaussian_blur(image, 1.5, channel_axis=-1)
        assert blurred.dtype == dtype
        assert np.array_equal(
            blurred, gaussian_blur(image.astype(dtype), 1.5, channel_axis=-1)
        )


def test_lowess_matches_statsmodels() -> None:
    """Reproduce statsmodels' LOWESS on even, random and repeated positions."""
    with np.load(VENDORED / "lowess.npz") as data:
        for i in range(3):
            np.testing.assert_allclose(
                lowess(data[f"y_{i}"], data[f"x_{i}"], 0.05),
                data[f"expected_{i}"],
                rtol=0,
                atol=1e-12,
            )
