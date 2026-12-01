# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/FocusISM_lib.py at d799720.
"""Focused signal reconstruction for image scanning microscopy data."""

from __future__ import annotations

import multiprocessing
from typing import TYPE_CHECKING, cast

import numpy as np
import scipy.optimize as opt
from joblib import Parallel, delayed

from ...common import gaussian_2d, normalized_gaussian_2d
from .._fingerprint import fingerprint
from ..apr import apr as reassign_pixels
from ._r2 import r2_score

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._types import Array

# %%


def fingerprint_model(xdata: Array, A: float, sigma: float, BKG: float = 0) -> Array:
    """Evaluate the Gaussian fingerprint model."""
    x = xdata[0, :]
    y = xdata[1, :]
    return gaussian_2d((A, 0, 0, sigma, BKG), x, y)


def two_gaussian_model(xdata: Array, sigma_A: float, B: float, sigma_B: float) -> Array:
    """Evaluate the two-component Gaussian model."""
    x = xdata[0, :]
    y = xdata[1, :]
    # sigma_A = 1.3*( 0.83 / np.sqrt(2*np.log(2)) )
    A = 1 - B
    return normalized_gaussian_2d(x, y, 0, 0, A, sigma_A) + normalized_gaussian_2d(
        x, y, 0, 0, B, sigma_B
    )


# %%


def fit_fingerprint(
    sub_img: Array,
    p0: Sequence[float] = (1, 1),
    Ndet: int = 5,
) -> tuple[Array, Array, Array]:
    """Fit a Gaussian model to a detector fingerprint."""
    # Calculate fingerprint

    # the summed channels keep the dtype of `sub_img`, which Array leaves open
    counts = cast("Array", fingerprint(sub_img))
    counts = counts / np.max(counts)

    # The two-dimensional domain of the fit.

    x = np.linspace(-(Ndet // 2), Ndet // 2, Ndet)
    X, Y = np.meshgrid(x, x)

    xdata = np.vstack((X.ravel(), Y.ravel()))

    # Fit fingerprint with a single gaussian function

    popt, _ = opt.curve_fit(fingerprint_model, xdata, counts.ravel(), p0)
    popt = cast("Array", popt)

    A = cast("float", popt[0])
    sigma_fing = cast("float", popt[1])
    BKG = 0

    fitted = fingerprint_model(xdata, A, sigma_fing, BKG).reshape(Ndet, Ndet)

    return counts, fitted, popt


def _split_micro_image(
    F: Array, total: float, sigma_A: float, B: float, sigma_B: float
) -> tuple[Array, Array, float]:
    """Return the background, the focused signal and the r2 of a fitted pixel.

    `F` is the micro-image divided by `total`, its photon count, and `B` is
    the fitted weight of the background, whose width is `sigma_B`.
    """
    X, Y = _micro_image_grid()
    sig = total * normalized_gaussian_2d(X, Y, 0, 0, 1 - B, sigma_A).ravel()
    bkg = total * normalized_gaussian_2d(X, Y, 0, 0, B, sigma_B).ravel()
    return bkg, sig, r2_score(F * total, sig + bkg)


def _micro_image_grid() -> tuple[Array, Array]:
    axis = np.linspace(-2, 2, 5)
    return cast("tuple[Array, Array]", tuple(np.meshgrid(axis, axis)))


def fit_pixel(
    F: Array,
    sigma_A: float,
    sigma_B_bound: float | None = None,
    threshold: float = 0,
    sigma_B: float | None = None,
) -> tuple[Array, Array, float, float]:
    """Split a micro-image into focused and background components.

    The 25 channels of `F` are fitted with two Gaussians of a 5 by 5 detector:
    the focused signal, whose width is `sigma_A`, and the background. With
    `sigma_B` given, the fit finds only the weight of the background, whose
    width is `sigma_B`; otherwise it fits the weight and the width, which is
    at least `sigma_B_bound`. The function returns the background, the signal,
    the width of the background and the r2 of the fit.

    A pixel whose photon count is not above `threshold` is returned as
    background, with a zero signal, a width of 0 and an r2 of 0. A pixel whose
    fit fails, because it does not converge or meets a value that is not
    finite, is returned the same way.

    Parameters
    ----------
    sigma_B_bound
        The lower bound of the fitted background width, `3 * sigma_A` when not
        given. Ignored when `sigma_B` is given.

    Raises
    ------
    ValueError
        If `sigma_B_bound` is above `4 * sigma_A`, the width the fit starts from.
    """
    if sigma_B is None and sigma_B_bound is not None and sigma_B_bound > 4 * sigma_A:
        raise ValueError(
            "sigma_B_bound must not exceed 4 * sigma_A, the width the fit starts from"
        )
    counts = F
    N = np.sum(F)  # Normalization factor - sum of all pixels
    if not N > threshold:
        return counts, np.zeros(F.shape), 0, 0
    F = F / N
    X, Y = _micro_image_grid()
    xdata = np.vstack((X.ravel(), Y.ravel()))
    try:
        if sigma_B is None:
            if sigma_B_bound is None:
                sigma_B_bound = 3 * sigma_A
            popt, _ = opt.curve_fit(
                lambda xdata, B, width: two_gaussian_model(xdata, sigma_A, B, width),
                xdata,
                F,
                [0.1, 4 * sigma_A],
                bounds=([0, sigma_B_bound], [1, np.inf]),
            )
            sigma_B = cast("float", popt[1])
        else:
            width = sigma_B
            popt, _ = opt.curve_fit(
                lambda xdata, B: two_gaussian_model(xdata, sigma_A, B, width),
                xdata,
                F,
                [0.5],
                bounds=(0, [1]),
            )
    except (RuntimeError, ValueError):
        return counts, np.zeros(F.shape), 0, 0
    B = cast("float", popt[0])
    bkg, sig, r2 = _split_micro_image(F, N, sigma_A, B, sigma_B)
    return bkg, sig, sigma_B, r2


# %%


def focus_ism(
    img: Array,
    sigma_B_bound: float | None = None,
    threshold: float = 0,
    apr: bool = True,
    calibration: str | Array = "manual",
    sum_results: bool = True,
    parallelize: bool = True,
) -> tuple[Array, Array, Array]:
    """Reconstruct focused and background signal from an ISM image.

    Parameters
    ----------
    sigma_B_bound
        The lower bound of the fitted background width, as a multiple of the
        width of the focused signal, 2 when not given.
    calibration
        The channels of a region of `img` that holds an isolated structure,
        whose fingerprint gives the width of the focused signal.
        `brighteyes.plotting.RegionSelector` draws such a region by hand.

    Raises
    ------
    ValueError
        If `calibration` is a string, such as the default `"manual"`, or if
        `sigma_B_bound` is above 4.
    """
    if isinstance(calibration, str):
        raise ValueError(  # noqa: TRY004
            "focus_ism no longer selects the calibration region by hand: draw it "
            "with brighteyes.plotting.RegionSelector and pass the cropped image"
        )

    sz = img.shape
    Ndet = int(np.sqrt(sz[-1]))

    usf = 10
    ref = Ndet**2 // 2

    # Adaptive pixel reassignment

    if apr == True:
        _, img_ism = reassign_pixels(img, usf, ref, filter_sigma=1)
        img_ism[img_ism < 0] = 0
    else:
        img_ism = img

    # Calibrate algorithm with fingerprint

    ism_sum = np.sum(img_ism, axis=2)

    _, _, popt = fit_fingerprint(calibration)
    sigma_fing = cast("float", popt[1])

    # Fit each micro-image with two Gaussians

    sz = img.shape
    img_reshaped = img_ism.reshape(sz[0] * sz[1], sz[2])

    N = multiprocessing.cpu_count() - 1

    sigma_A = sigma_fing

    if sigma_B_bound is None:
        sigma_B_bound = 2 * sigma_A
    else:
        sigma_B_bound *= sigma_A

    results: list[tuple[Array, Array, float, float]]
    if parallelize == True:
        print("Focus-ISM - parallel:")
        results = cast(
            "list[tuple[Array, Array, float, float]]",
            Parallel(n_jobs=N, backend="threading")(
                delayed(fit_pixel)(
                    img_reshaped[i, :],
                    sigma_A,
                    sigma_B_bound=sigma_B_bound,
                    threshold=threshold,
                )
                for i in range(sz[0] * sz[1])
            ),
        )
    else:
        results = []
        print("Focus-ISM:")
        for i in range(sz[0] * sz[1]):
            results.append(
                fit_pixel(
                    img_reshaped[i, :],
                    sigma_A,
                    sigma_B_bound=sigma_B_bound,
                    threshold=threshold,
                )
            )

    # Reshape

    bkg = np.asarray([results[j][0] for j in range(len(results))]).reshape(
        sz[0], sz[1], sz[2]
    )

    sig = np.asarray([results[j][1] for j in range(len(results))]).reshape(
        sz[0], sz[1], sz[2]
    )

    if sum_results == True:
        bkg_sum = np.sum(bkg, axis=2)

        focus_sum = np.sum(sig, axis=2)

        return focus_sum, bkg_sum, ism_sum

    else:
        return sig, bkg, img_ism
