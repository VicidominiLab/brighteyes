# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/FocusISM_lib.py at d799720.
"""Focused signal reconstruction for image scanning microscopy data."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, cast

import numpy as np
import scipy.optimize as opt
import torch

from ...common import fit_batched, gaussian_2d, normalized_gaussian_2d, select_device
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


def _micro_image_grid() -> tuple[Array, Array]:
    axis = np.linspace(-2, 2, 5)
    return cast("tuple[Array, Array]", tuple(np.meshgrid(axis, axis)))


def _gaussian(radii: torch.Tensor, precision: float | torch.Tensor) -> torch.Tensor:
    # a Gaussian of width precision**-0.5 at each squared radius, summing to 1
    values = torch.exp(-radii * precision / 2)
    return values / values.sum(dim=-1, keepdim=True)


def _fit_block(
    counts: Array,
    sigma_A: float,
    sigma_B_bound: float,
    sigma_B: float | None,
    device: torch.device,
) -> tuple[Array, Array, Array, Array]:
    """Split each row of `counts`, a micro-image, by one batched fit.

    The free fit works on the precision of the background, `1 / width**2`,
    so a background that keeps widening stops at the bound 0, an infinite
    width, where a fit of the width would follow it without end. It starts
    each row twice, from the width SciPy's fit started from and from the
    bound of the width, and keeps the start that ends at the lower cost.
    Return the background, the signal and the width of the background of
    each row, and whether its fit converged; the other values of a row whose
    fit did not converge mean nothing.
    """
    axis = np.linspace(-2, 2, 5)
    radii = torch.from_numpy(np.add.outer(axis**2, axis**2).ravel()).to(device)
    data = torch.from_numpy(np.ascontiguousarray(counts, dtype=np.float64)).to(device)
    totals = data.sum(dim=-1, keepdim=True)
    focused = sigma_A**-2.0

    def model(
        radii: torch.Tensor,
        parameters: torch.Tensor,
        rows: torch.Tensor | None = None,
    ) -> torch.Tensor:
        weight = parameters[:, :1]
        precision = parameters[:, 1:] if sigma_B is None else sigma_B**-2.0
        return (1 - weight) * _gaussian(radii, focused) + weight * _gaussian(
            radii, precision
        )

    if sigma_B is None:
        starts = [[0.1, (4 * sigma_A) ** -2.0]]
        # a bound of 0 or below leaves the width free, with no bound to start from
        upper = [1.0, np.inf]
        if sigma_B_bound > 0:
            upper[1] = sigma_B_bound**-2.0
            starts.append([0.1, upper[1]])
    else:
        # the model is linear in the weight, so one start finds its minimum
        starts, upper = [[0.5]], [1.0]
    rows = len(data)
    normalized = (data / totals).repeat(len(starts), 1)
    parameters, converged = fit_batched(
        model,
        radii,
        normalized,
        torch.tensor(starts, dtype=torch.float64).repeat_interleave(rows, dim=0),
        torch.zeros(len(upper), dtype=torch.float64),
        torch.tensor(upper, dtype=torch.float64),
        device=device,
    )
    cost = ((model(radii, parameters) - normalized) ** 2).sum(dim=-1)
    best = torch.where(torch.isnan(cost), torch.inf, cost).view(-1, rows).argmin(0)
    chosen = best * rows + torch.arange(rows, device=device)
    parameters, converged = parameters[chosen], converged[chosen]
    weight = parameters[:, :1]
    if sigma_B is None:
        precision = parameters[:, 1:]
        width = parameters[:, 1] ** -0.5
    else:
        precision = torch.full_like(weight, sigma_B**-2.0)
        width = torch.full_like(weight[:, 0], sigma_B)
    background = totals * weight * _gaussian(radii, precision)
    signal = totals * (1 - weight) * _gaussian(radii, focused)
    return (
        background.cpu().numpy(),
        signal.cpu().numpy(),
        width.cpu().numpy(),
        converged.cpu().numpy(),
    )


def _fit_with_scipy(
    F: Array, sigma_A: float, sigma_B_bound: float, sigma_B: float | None
) -> tuple[Array, Array, float]:
    """Split one micro-image by SciPy's `curve_fit`, as the per-pixel fit did.

    Return the background, the signal and the width of the background.
    `curve_fit` raises `RuntimeError` or `ValueError` when the fit fails.
    """
    N = np.sum(F)
    F = F / N
    X, Y = _micro_image_grid()
    xdata = np.vstack((X.ravel(), Y.ravel()))
    if sigma_B is None:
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
    B = cast("float", popt[0])
    sig = N * normalized_gaussian_2d(X, Y, 0, 0, 1 - B, sigma_A).ravel()
    bkg = N * normalized_gaussian_2d(X, Y, 0, 0, B, sigma_B).ravel()
    return bkg, sig, sigma_B


# the memory of a batched fit grows with its pixels, about 20 kB each with
# both starts, so a large image is fitted a block of pixels at a time
_PIXELS_PER_BLOCK: Final = 8192
# a GPU pays a fixed cost for each iteration of a block, so it fits larger
# blocks, which its memory holds
_PIXELS_PER_BLOCK_CUDA: Final = 65536


def _split_micro_images(
    counts: Array,
    sigma_A: float,
    sigma_B_bound: float,
    sigma_B: float | None,
    device: str | torch.device,
) -> tuple[Array, Array, Array, Array]:
    """Split each row of `counts`, a micro-image, as `fit_pixel` splits one.

    The rows are fitted in blocks of `_PIXELS_PER_BLOCK`, or of
    `_PIXELS_PER_BLOCK_CUDA` on a CUDA device, by `_fit_block`, and
    a row whose batched fit does not converge is fitted again on its own by
    `_fit_with_scipy`. Return the background, the signal and the width of the
    background of each row, and whether it was fitted; the other values of a
    row whose SciPy fit failed too mean nothing.
    """
    target = select_device(device)
    background = np.empty(counts.shape)
    signal = np.empty(counts.shape)
    width = np.empty(len(counts))
    converged = np.empty(len(counts), dtype=bool)
    pixels_per_block = (
        _PIXELS_PER_BLOCK_CUDA if target.type == "cuda" else _PIXELS_PER_BLOCK
    )
    for first in range(0, len(counts), pixels_per_block):
        block = slice(first, first + pixels_per_block)
        (
            background[block],
            signal[block],
            width[block],
            converged[block],
        ) = _fit_block(counts[block], sigma_A, sigma_B_bound, sigma_B, target)
    fitted = converged.copy()
    for row in np.flatnonzero(~converged):
        try:
            background[row], signal[row], width[row] = _fit_with_scipy(
                counts[row], sigma_A, sigma_B_bound, sigma_B
            )
        except (RuntimeError, ValueError):
            continue
        fitted[row] = True
    return background, signal, width, fitted


def fit_pixel(
    F: Array,
    sigma_A: float,
    sigma_B_bound: float | None = None,
    threshold: float = 0,
    sigma_B: float | None = None,
    *,
    device: str | torch.device = "auto",
) -> tuple[Array, Array, float, float]:
    """Split a micro-image into focused and background components.

    The 25 channels of `F` are fitted with two Gaussians of a 5 by 5 detector:
    the focused signal, whose width is `sigma_A`, and the background. With
    `sigma_B` given, the fit finds only the weight of the background, whose
    width is `sigma_B`; otherwise it fits the weight and the width, which is
    at least `sigma_B_bound`. The function returns the background, the signal,
    the width of the background and the r2 of the fit.

    The fit runs through [`fit_batched`][brighteyes.common.fit_batched]. The
    free fit starts from a background of `4 * sigma_A` and, when
    `sigma_B_bound` is positive, from one at `sigma_B_bound`, and keeps the
    start that fits `F` better. A background that it finds flat across the
    detector gets an infinite width. A fit that does not converge is fitted
    again with SciPy's `curve_fit`.

    A batched fit of a single pixel takes longer than SciPy's `curve_fit`, so
    split many pixels with one call of
    [`focus_ism`][brighteyes.imaging.focus_ism.focus_ism], which fits them
    together. When this function runs in a loop, pass `device="cpu"`, so that
    each pixel is not copied to a GPU on its own.

    A pixel whose photon count is not above `threshold` is returned as
    background, with a zero signal, a width of 0 and an r2 of 0. A pixel whose
    SciPy fit fails too, because it does not converge or meets a value that
    is not finite, is returned the same way.

    Parameters
    ----------
    sigma_B_bound
        The lower bound of the fitted background width, `3 * sigma_A` when not
        given. Ignored when `sigma_B` is given.
    device
        Where to fit, as [`select_device`][brighteyes.common.select_device]
        reads it.

    Raises
    ------
    ValueError
        If `sigma_B_bound` is above `4 * sigma_A`, the width the fit starts from.
    """
    if sigma_B_bound is None:
        sigma_B_bound = 3 * sigma_A
    elif sigma_B is None:
        _check_width_bound(sigma_A, sigma_B_bound)
    N = np.sum(F)
    if not N > threshold:
        return F, np.zeros(F.shape), 0, 0
    background, signal, width, fitted = _split_micro_images(
        F[None], sigma_A, sigma_B_bound, sigma_B, device
    )
    if not fitted[0]:
        return F, np.zeros(F.shape), 0, 0
    return (
        background[0],
        signal[0],
        float(width[0]) if sigma_B is None else sigma_B,
        r2_score(F, background[0] + signal[0]),
    )


def _check_width_bound(sigma_A: float, sigma_B_bound: float) -> None:
    if sigma_B_bound > 4 * sigma_A:
        raise ValueError(
            "sigma_B_bound must not exceed 4 * sigma_A, the width the fit starts from"
        )


# %%


def focus_ism(
    img: Array,
    *,
    calibration: Array,
    sigma_B_bound: float | None = None,
    threshold: float = 0,
    apr: bool = True,
    sum_results: bool = True,
    device: str | torch.device = "auto",
) -> tuple[Array, Array, Array]:
    """Reconstruct focused and background signal from an ISM image.

    Every micro-image is split as [`fit_pixel`][brighteyes.imaging.focus_ism.fit_pixel]
    splits one, in batched fits of 8192 micro-images at a time, or 65536 on
    a CUDA device.

    Parameters
    ----------
    calibration
        The channels of a region of `img` that holds an isolated structure,
        whose fingerprint gives the width of the focused signal.
        `brighteyes.plotting.RegionSelector` draws such a region by hand.
    sigma_B_bound
        The lower bound of the fitted background width, as a multiple of the
        width of the focused signal, 2 when not given.
    device
        Where to fit, as [`select_device`][brighteyes.common.select_device]
        reads it.

    Raises
    ------
    ValueError
        If `sigma_B_bound` is above 4.
    """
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

    sigma_A = sigma_fing

    if sigma_B_bound is None:
        sigma_B_bound = 2 * sigma_A
    else:
        sigma_B_bound *= sigma_A
    _check_width_bound(sigma_A, sigma_B_bound)

    # a pixel that is not fitted, or whose fit fails, keeps its counts as background
    bkg = img_ism.astype(np.float64)
    sig = np.zeros(bkg.shape)
    fitted = ism_sum > threshold
    background, signal, _, split = _split_micro_images(
        img_ism[fitted], sigma_A, sigma_B_bound, None, device
    )
    fitted[fitted] = split
    bkg[fitted] = background[split]
    sig[fitted] = signal[split]

    if sum_results == True:
        bkg_sum = np.sum(bkg, axis=2)

        focus_sum = np.sum(sig, axis=2)

        return focus_sum, bkg_sum, ism_sum

    else:
        return sig, bkg, img_ism
