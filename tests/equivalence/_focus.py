"""Compare focusISM splits by their values or by the cost of their fits."""

from typing import cast

import numpy as np
from scipy.optimize import minimize_scalar

from brighteyes.imaging.apr import apr as reassign_pixels
from brighteyes.imaging.focus_ism import fit_fingerprint, fit_pixel

_AXIS = np.linspace(-2, 2, 5)
_RADII = np.add.outer(_AXIS**2, _AXIS**2).ravel()


def _gaussians(precisions: np.ndarray) -> np.ndarray:
    values = np.exp(-np.multiply.outer(precisions, _RADII) / 2)
    return cast("np.ndarray", values / values.sum(axis=-1, keepdims=True))


def _costs(
    counts: np.ndarray, weight: float, sigma_A: float, precisions: np.ndarray
) -> np.ndarray:
    model = (1 - weight) * _gaussians(np.asarray(sigma_A**-2.0)) + weight * _gaussians(
        precisions
    )
    return cast("np.ndarray", ((model - counts / counts.sum()) ** 2).sum(axis=-1))


def lowest_cost(
    counts: np.ndarray, weight: float, sigma_A: float, sigma_B_bound: float
) -> float:
    """Return the lowest cost of a split of `counts` whose background has `weight`.

    The cost is the one the fit of `fit_pixel` minimises, and the width of the
    background runs over every value from `sigma_B_bound` up, including a
    flat background. A grid of its precision, `1 / width**2`, finds the
    lowest of its minima, which a bounded search then refines.
    """
    precisions = np.linspace(0, sigma_B_bound**-2.0, 1001)
    costs = _costs(counts, weight, sigma_A, precisions)
    best = int(np.argmin(costs))
    refined = minimize_scalar(
        lambda precision: _costs(counts, weight, sigma_A, np.asarray(precision)),
        bounds=(precisions[max(best - 1, 0)], precisions[min(best + 1, 1000)]),
        method="bounded",
        options={"xatol": 1e-15},
    )
    return min(float(refined.fun), float(costs[best]))


def assert_focus_split(
    new: tuple[np.ndarray, np.ndarray],
    old: tuple[np.ndarray, np.ndarray],
    image: np.ndarray,
    calibration: np.ndarray,
    *,
    sigma_B_bound: float = 2,
    apr: bool = True,
    atol: tuple[float, float],
) -> None:
    """Check focusISM's signal and background against older ones, pixel by pixel.

    `new` and `old` each hold a signal and a background, summed over the
    channels or not, of `focus_ism` called on `image` with `calibration`,
    `sigma_B_bound` and `apr`. A pixel passes when its values are within
    `atol`, a tolerance for each map, of the old ones.

    The batched fit can split a pixel differently by more than `atol` in two
    ways. It stops closer to the least-squares minimum than SciPy did, which
    moves the split where the cost is nearly flat along the weight or the
    width of the background. It also starts from the width bound as well as
    from SciPy's start and keeps the start that ends at the lower cost, so
    where the cost has two minima of almost equal depth, one with a flat
    background and one at the bound, it can end in the minimum SciPy did not
    reach. Such a pixel passes when the cost of its new split is lower than
    the lowest cost a split with the old background weight can reach, which
    `lowest_cost` finds by fitting the width at that weight, because the old
    results hold no width.
    """
    for new_map, old_map in zip(new, old, strict=True):
        assert (new_map.shape, new_map.dtype) == (old_map.shape, old_map.dtype)
    if apr:
        # the reassignment focus_ism applies before it fits the micro-images
        _, micro_images = reassign_pixels(
            image, 10, image.shape[-1] // 2, filter_sigma=1
        )
        micro_images[micro_images < 0] = 0
    else:
        micro_images = image
    sigma_A = float(fit_fingerprint(calibration)[2][1])
    rows, columns = micro_images.shape[:2]
    close = np.ones((rows, columns), dtype=bool)
    for new_map, old_map, map_atol in zip(new, old, atol, strict=True):
        within = np.isclose(new_map, old_map, rtol=0, atol=map_atol, equal_nan=True)
        close &= within.reshape(rows, columns, -1).all(axis=-1)
    worse = {}
    for y, x in np.argwhere(~close):
        counts = micro_images[y, x]
        background, signal, width, _ = fit_pixel(
            counts, sigma_A, sigma_B_bound * sigma_A, device="cpu"
        )
        # the cost is that of the split focus_ism returned for the pixel
        np.testing.assert_allclose(signal.sum(), new[0][y, x].sum(), rtol=1e-9)
        cost = float((((background + signal - counts) / counts.sum()) ** 2).sum())
        weight = float(old[1][y, x].sum() / counts.sum())
        reachable = lowest_cost(counts, weight, sigma_A, sigma_B_bound * sigma_A)
        # a width of 0 marks a pixel whose fit failed and kept its counts
        if width == 0 or not cost < reachable:
            worse[int(y), int(x)] = (
                new[0][y, x].sum(),
                old[0][y, x].sum(),
                cost,
                reachable,
            )
    assert not worse, f"(signal, old signal, cost, old weight's lowest cost): {worse}"
