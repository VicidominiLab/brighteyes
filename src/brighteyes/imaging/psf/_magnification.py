"""Estimate detector magnification from measured channel shifts."""

from __future__ import annotations

# Origin: VicidominiLab/s2ISM, src/s2ism/mag_finder.py at 10bb5fc.
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize
from scipy.signal import convolve
from scipy.special import jv

if TYPE_CHECKING:
    from collections.abc import Mapping

FloatArray = NDArray[np.floating[Any]]


def simulate_scalar_psf(r: FloatArray, wl: float, na: float) -> FloatArray:
    """Calculate a scalar point-spread function for a circular aperture."""
    k = 2 * np.pi / wl
    x = k * r * na

    psf = np.ones_like(x) * 0.5
    np.divide(jv(1, x), x, out=psf, where=(x != 0))
    psf = np.abs(psf) ** 2

    return psf


def simulate_scalar_detection_psf(
    r: FloatArray,
    wl: float,
    na: float,
    pxdim: float,
    pxpitch: float,
    m: float | FloatArray,
) -> FloatArray:
    """Calculate a scalar detection point-spread function."""
    psf = simulate_scalar_psf(r, wl, na)
    pinhole = rectangle_function(r - pxpitch / m, pxdim / m)
    psf_det = convolve(psf, pinhole, mode="same")

    return cast("FloatArray", psf_det)


def rectangle_function(r: FloatArray, d: float | FloatArray) -> FloatArray:
    """Evaluate a normalized rectangular function."""
    r = np.where(abs(r) <= d / 2, 1, 0)
    return r / d


def theoretical_shift(
    m: float | FloatArray,
    wl_ex: float,
    wl_em: float,
    pxpitch: float,
    pxdim: float,
    na: float,
) -> np.float64:
    """Calculate the theoretical channel shift for a magnification."""
    airy_unit = 1.22 * wl_em / na  # nm
    pxsize = 0.1  # nm
    range_x = int(airy_unit / pxsize)
    ref = np.arange(-range_x, range_x + 1) * pxsize

    psf_det = simulate_scalar_detection_psf(ref, wl_em, na, pxdim, pxpitch, m)
    psf_ex = simulate_scalar_psf(ref, wl_ex, na)
    psf_conf = psf_det * psf_ex

    shift = cast("np.float64", ref[np.argmax(psf_conf)])

    return shift


def magnification_loss(
    x: float | FloatArray,
    shift_exp: float,
    wl_ex: float,
    wl_em: float,
    pxpitch: float,
    pxdim: float,
    na: float,
) -> np.float64:
    """Return squared error between theoretical and measured channel shifts."""
    shift_t = theoretical_shift(x, wl_ex, wl_em, pxpitch, pxdim, na)
    loss_func = np.linalg.norm(shift_t - shift_exp) ** 2
    return cast("np.float64", loss_func)


def estimate_magnification(
    shift: float,
    wl_ex: float,
    wl_em: float,
    pxpitch: float,
    pxdim: float,
    na: float,
    m_0: float = 500,
    tol: float = 1e-6,
    opt: Mapping[str, int] | None = None,
) -> np.float64:
    """Estimate the magnification whose theoretical channel shift is `shift`.

    The Nelder-Mead search starts from `m_0` and stops at `tol`, with the
    options `opt` of [`scipy.optimize.minimize`][], by default at most 10000
    iterations. A search that does not converge prints its message and returns
    the last magnification it reached.
    """
    if opt is None:
        opt = {"maxiter": 10000}
    result = minimize(
        magnification_loss,
        x0=m_0,
        args=(shift, wl_ex, wl_em, pxpitch, pxdim, na),
        options=opt,
        tol=tol,
        method="Nelder-Mead",
    )

    if not result.success:
        print("Minimization did not succeed.")
        print(result.message)

    return cast("np.float64", result.x[0])
