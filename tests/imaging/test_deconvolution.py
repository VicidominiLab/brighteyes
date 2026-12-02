import numpy as np
import pytest
from scipy.signal import convolve

from brighteyes.imaging.deconvolution import richardson_lucy_multi_image


@pytest.mark.parametrize(
    ("image_shape", "psf_shape"),
    [((12, 9), (5, 7)), ((8, 8), (8, 6)), ((6, 7, 8), (3, 4, 5))],
)
def test_deconvolution_matches_direct_convolutions(
    image_shape: tuple[int, ...], psf_shape: tuple[int, ...]
) -> None:
    """Agree in double precision with a loop of direct convolutions, for float32 PSFs too."""
    rng = np.random.default_rng(0)
    psf = rng.uniform(0.1, 1.0, size=(*psf_shape, 3)).astype(np.float32)
    image = rng.poisson(50.0, size=(*image_shape, 3)).astype(np.float64)
    background = np.full(image.shape, 0.5)

    kernel = psf / psf.sum()
    flipped = np.flip(kernel, axis=tuple(range(len(psf_shape))))
    expected = np.ones(image_shape)
    for _ in range(4):
        update = np.zeros(image_shape)
        for channel in range(3):
            blurred = convolve(expected, kernel[..., channel], "same", "direct")
            ratio = image[..., channel] / (blurred + background[..., channel])
            update += convolve(ratio, flipped[..., channel], "same", "direct")
        expected = expected * update / (1 + 0.01 * expected)

    result = richardson_lucy_multi_image(
        psf, image, bkg=background, max_iter=4, reg=0.01, device="cpu"
    )
    assert result is not None
    np.testing.assert_allclose(result, expected, rtol=1e-12)
