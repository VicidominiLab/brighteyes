import numpy as np

from brighteyes.imaging.s2ism import reconstruct_in_batches


def test_batches_keep_the_saved_iterations() -> None:
    """Return each saved iteration of a batched reconstruction, stitched like the last."""
    rng = np.random.default_rng(0)
    dset = rng.poisson(10.0, size=(32, 32, 9)).astype(np.float64)
    axis = np.arange(11) - 5
    x, y = np.meshgrid(axis, axis, indexing="ij")
    shifts = rng.uniform(-2, 2, size=(9, 2))
    plane = np.stack(
        [np.exp(-((x - dx) ** 2 + (y - dy) ** 2) / 8.0) for dx, dy in shifts], axis=-1
    )
    psf = np.stack([plane, np.roll(plane, 2, axis=0)])
    psf /= psf.sum()

    def batched(**options: object) -> np.ndarray:
        return reconstruct_in_batches(dset, psf, [20, 20], 4, device="cpu", **options)  # type: ignore[arg-type]

    saved = batched(max_iter=3, rep_to_save="all")
    assert saved.shape == (4, 2, 32, 32)
    # entry k holds the object before update k, in single precision, so it is
    # the result of a reconstruction limited to k - 1 iterations
    for entry in (2, 3):
        np.testing.assert_allclose(
            saved[entry], batched(max_iter=entry - 1), rtol=0, atol=1e-4
        )
    np.testing.assert_array_equal(
        batched(max_iter=3, rep_to_save=[1, 3]), saved[[1, 3]]
    )
