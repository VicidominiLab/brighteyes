# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/FocusISM_lib.py at d799720.
"""Focused signal reconstruction for image scanning microscopy data."""

from __future__ import annotations

import multiprocessing
from typing import TYPE_CHECKING, cast

import numpy as np
import scipy.optimize as opt
from joblib import Parallel, delayed

from ...common import gaussian_2d, normalized_gaussian_2d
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

    fingerprint = np.sum(sub_img, axis=(0, 1)).reshape(Ndet, Ndet)
    fingerprint = fingerprint / np.max(fingerprint)

    # The two-dimensional domain of the fit.

    x = np.linspace(-(Ndet // 2), Ndet // 2, Ndet)
    X, Y = np.meshgrid(x, x)

    xdata = np.vstack((X.ravel(), Y.ravel()))

    # Fit fingerprint with a single gaussian function

    popt, _ = opt.curve_fit(fingerprint_model, xdata, fingerprint.ravel(), p0)
    popt = cast("Array", popt)

    A = cast("float", popt[0])
    sigma_fing = cast("float", popt[1])
    BKG = 0

    fitted = fingerprint_model(xdata, A, sigma_fing, BKG).reshape(Ndet, Ndet)

    return fingerprint, fitted, popt


# %%


def pixel_fit_2(
    F: Array,
    sigma_A: float,
    sigma_B_bound: float | None = None,
    threshold: float = 0,
) -> tuple[Array, Array, float, float]:
    """Split a micro-image into focused and background components."""
    sigma_B: float
    r2: float
    """Split a micro-image into focused and background components."""

    if sigma_B_bound is None:
        sigma_B_bound = 3 * sigma_A

    N = np.sum(F)  # Normalization factor - sum of all pixels

    if N > threshold:  # Thresholding
        F = F / N

        # The two-dimensional domain of the fit.

        xmin, xmax, nx = -2, 2, 5
        ymin, ymax, ny = -2, 2, 5
        x, y = np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny)
        X, Y = np.meshgrid(x, y)

        # Ravel the meshgrids of X, Y points to a pair of 1-D arrays.

        xdata = np.vstack((X.ravel(), Y.ravel()))

        # Perform fitting

        p0 = [0.1, 4 * sigma_A]
        fit_model = lambda xdata, B, sigma_B: two_gaussian_model(
            xdata, sigma_A, B, sigma_B
        )

        try:
            popt, _ = opt.curve_fit(
                fit_model, xdata, F, p0, bounds=([0, sigma_B_bound], [1, np.inf])
            )
            popt = cast("Array", popt)
            A = 1 - cast("float", popt[0])
            B = cast("float", popt[0])
            sigma_B = cast("float", popt[1])
        except Exception:  # noqa: BLE001
            bkg = F
            sig = np.zeros(F.shape)
            sigma_B = 0
            return bkg, sig, sigma_B, 0

        sig = N * normalized_gaussian_2d(X, Y, 0, 0, A, sigma_A).ravel()
        bkg = N * normalized_gaussian_2d(X, Y, 0, 0, B, sigma_B).ravel()

        r2 = r2_score(F * N, sig + bkg)
    else:
        bkg = F
        sig = np.zeros(F.shape)
        sigma_B = 0
        r2 = 0

    return bkg, sig, sigma_B, r2


def pixel_fit_1(
    F: Array,
    sigma_A: float,
    sigma_B: float,
    threshold: float = 0,
) -> tuple[Array, Array, float]:
    """Split a micro-image using a fixed background width."""
    r2: float
    """Split a micro-image using a fixed background width."""

    N = np.sum(F)  # Normalization factor - sum of all pixels

    if N > threshold:  # Thresholding
        F = F / N

        # The two-dimensional domain of the fit.

        xmin, xmax, nx = -2, 2, 5
        ymin, ymax, ny = -2, 2, 5
        x, y = np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny)
        X, Y = np.meshgrid(x, y)

        # Ravel the meshgrids of X, Y points to a pair of 1-D arrays.

        xdata = np.vstack((X.ravel(), Y.ravel()))

        # Perform fitting

        p0 = [0.5]
        fit_model = lambda xdata, B: two_gaussian_model(xdata, sigma_A, B, sigma_B)
        popt, _ = opt.curve_fit(fit_model, xdata, F, p0, bounds=(0, [1]))

        # Classify signal and background

        A = 1 - cast("float", popt[0])
        B = cast("float", popt[0])

        sig = N * normalized_gaussian_2d(X, Y, 0, 0, A, sigma_A).ravel()
        bkg = N * normalized_gaussian_2d(X, Y, 0, 0, B, sigma_B).ravel()

        r2 = r2_score(F * N, sig + bkg)
    else:
        bkg = F
        sig = np.zeros(F.shape)
        r2 = 0

    return bkg, sig, r2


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
    calibration
        The channels of a region of `img` that holds an isolated structure,
        whose fingerprint gives the width of the focused signal.
        `brighteyes.plotting.RegionSelector` draws such a region by hand.

    Raises
    ------
    ValueError
        If `calibration` is a string, such as the default `"manual"`.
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
                delayed(pixel_fit_2)(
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
                pixel_fit_2(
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
