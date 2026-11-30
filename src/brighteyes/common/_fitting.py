# Origin: VicidominiLab/s2ISM, src/s2ism/misalignment.py at 10bb5fc.
# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/FocusISM_lib.py at d799720.
# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Tools_lib.py at d799720.
# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/alignment.py at 821248e.
"""Gaussian models and fits of curves and images."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, SupportsFloat, cast

import numpy as np
from numpy.linalg import inv
from numpy.typing import NDArray
from scipy import optimize as scipy_optimize
from scipy.optimize import least_squares

from ._arrays import as_numpy

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import ArrayLike

Array = NDArray[Any]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def gaussian_2d(
    params: FloatArray | Sequence[float],
    x: FloatArray | IntArray,
    y: FloatArray | IntArray,
) -> FloatArray:
    """Evaluate a two-dimensional Gaussian."""
    a, x0, y0, sigma, b = params
    return cast(
        "np.ndarray",
        a * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * sigma**2)) + b,
    )


def _gaussian_2d_residuals(
    params: FloatArray,
    x: FloatArray | IntArray,
    y: FloatArray | IntArray,
    data: FloatArray,
) -> FloatArray:
    """Return residuals between a Gaussian model and measured data."""
    model = gaussian_2d(params, x, y)
    return (model - data).ravel()


def fit_gaussian_2d(
    image: FloatArray,
) -> tuple[np.float64, np.float64, FloatArray, FloatArray] | None:
    """Fit a two-dimensional Gaussian to an image."""
    image = image / image.max()  # Normalize

    h, w = image.shape
    y, x = np.mgrid[0:h, 0:w]

    # Initial guess
    a0 = image.max() - image.min()
    x0_0 = (w - 1) / 2
    y0_0 = (h - 1) / 2
    sigma0 = min(h, w) / 4
    b0 = image.min()
    p0 = [a0, x0_0, y0_0, sigma0, b0]

    # Parameter bounds
    bounds = (
        [0, 0, 0, 0.5, 0],  # lower bounds
        [image.max(), w, h, w, image.min()],  # upper bounds
    )

    result = least_squares(
        _gaussian_2d_residuals,
        p0,
        args=(x, y, image),
        bounds=bounds,
        method="trf",
        loss="cauchy",
        f_scale=0.1,  # sensitivity to outliers
    )

    gfit = gaussian_2d(result.x, x, y)

    if result.success:
        _, x0, y0, _, _ = result.x
        return x0 - x0_0, y0 - y0_0, result.x, gfit
    else:
        return None  # fitting failed


def normalized_gaussian_2d(
    x: Array, y: Array, x0: float, y0: float, A: float, sigma: float
) -> Array:
    """Evaluate a normalized two-dimensional Gaussian."""
    gauss = gaussian_2d((1, x0, y0, sigma, 0), x, y)
    return cast("Array", A * gauss / np.sum(gauss))


def multivariate_gaussian(
    X: FloatArray, Y: FloatArray, M1: FloatArray, M2: FloatArray
) -> Array:
    """Evaluate a two-dimensional multivariate Gaussian."""
    S = np.asarray([X, Y])
    S = np.moveaxis(S, 0, 2) - M1

    A = inv(M2)

    B = np.einsum("ij, lmj -> ilm", A, S)
    C = np.einsum("ijk, kij -> ij", S, B)

    g = np.exp(-0.5 * C)

    return cast("np.ndarray", g)


def _wrap_to_period(
    x: ArrayLike, period: SupportsFloat, center: SupportsFloat = 0.0
) -> Any:
    period = float(period)
    center = float(center)
    return center + np.mod(np.asarray(x) - center + 0.5 * period, period) - 0.5 * period


def _normalize_circular_params(
    circular_params: dict[int, float] | Iterable[int | tuple[int, float | None]] | None,
    n_params: int,
    lb: np.ndarray,
    ub: np.ndarray,
    p0: np.ndarray,
) -> dict[int, dict[str, float]]:
    if circular_params is None:
        return {}

    circular_items: Iterable[Any]
    if isinstance(circular_params, dict):
        circular_items = circular_params.items()
    else:
        circular_items = circular_params

    normalized: dict[int, dict[str, float]] = {}
    for item in circular_items:
        if isinstance(item, tuple) and len(item) == 2:
            idx, period = item
        else:
            idx, period = item, None

        idx = int(idx)
        if idx < 0 or idx >= n_params:
            raise IndexError(f"circular parameter index out of range: {idx}")

        if period is None:
            if np.isfinite(lb[idx]) and np.isfinite(ub[idx]):
                period = ub[idx] - lb[idx]
            else:
                raise ValueError(
                    f"missing circular period for parameter {idx}; provide it explicitly "
                    "or use finite bounds so it can be inferred"
                )

        if float(period) <= 0:
            raise ValueError(f"circular period must be positive for parameter {idx}")

        if np.isfinite(lb[idx]) and np.isfinite(ub[idx]):
            center = 0.5 * (lb[idx] + ub[idx])
        else:
            center = float(p0[idx])

        normalized[idx] = {"period": float(period), "center": float(center)}

    return normalized


def curve_fit_circular(
    f: Callable[..., Any],
    xdata: ArrayLike,
    ydata: ArrayLike,
    p0: ArrayLike | None = None,
    sigma: ArrayLike | None = None,
    absolute_sigma: bool = False,
    bounds: Sequence[ArrayLike] = (-np.inf, np.inf),
    circular_curve_period: SupportsFloat | None = None,
    circular_curve_center: SupportsFloat = 0.0,
    circular_params: dict[int, float]
    | Iterable[int | tuple[int, float | None]]
    | None = None,
    maxfev: int | None = None,
    method: str = "trf",
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    ``curve_fit``-like helper aware of circular data and circular parameters.

    Parameters
    ----------
    f : callable
        Model function ``f(xdata, *params)``.
    xdata, ydata : array-like
        Input coordinates and observations.
    p0, sigma, absolute_sigma, bounds, maxfev :
        Same meaning as in ``scipy.optimize.curve_fit``.
    circular_curve_period : float, optional
        If provided, residuals are wrapped onto a circle with this period.
    circular_curve_center : float, default 0.0
        Center of the wrapped residual interval.
    circular_params : dict or iterable, optional
        Circular parameters. A dict maps ``param_index -> period``. If an
        iterable is used, each item can be either ``index`` or
        ``(index, period)``. When only the index is given, the period is
        inferred from finite bounds.

    Returns
    -------
    popt, pcov : ndarray
        Best-fit parameters and covariance, like ``curve_fit``.
    """
    xdata = np.asarray(xdata)
    ydata = as_numpy(ydata, dtype=float)

    if p0 is None:
        raise ValueError("curve_fit_circular requires an explicit p0")
    p0 = as_numpy(p0, dtype=float)

    n_params = len(p0)

    lb, ub = bounds
    lb = np.broadcast_to(np.asarray(lb, dtype=float), (n_params,)).copy()
    ub = np.broadcast_to(np.asarray(ub, dtype=float), (n_params,)).copy()

    circular_params = _normalize_circular_params(circular_params, n_params, lb, ub, p0)

    if sigma is None:
        sigma_array = None
    else:
        sigma_array = np.asarray(sigma, dtype=float)

    def wrap_params(params: ArrayLike) -> np.ndarray:
        params_wrapped = np.asarray(params, dtype=float).copy()
        for idx, spec in circular_params.items():
            params_wrapped[idx] = _wrap_to_period(
                params_wrapped[idx],
                period=spec["period"],
                center=spec["center"],
            )
        return params_wrapped

    def residuals(params: ArrayLike) -> np.ndarray:
        params_eval = wrap_params(params)
        y_model = as_numpy(f(xdata, *params_eval), dtype=float)
        resid = y_model - ydata
        if circular_curve_period is not None:
            resid = _wrap_to_period(
                resid,
                period=circular_curve_period,
                center=circular_curve_center,
            )
        if sigma_array is not None:
            resid = resid / sigma_array
        # _wrap_to_period is typed as Any, so is the residual
        return cast("np.ndarray", resid)

    p0_internal = p0.copy()
    for idx, spec in circular_params.items():
        p0_internal[idx] = _wrap_to_period(
            p0_internal[idx],
            period=spec["period"],
            center=spec["center"],
        )

    for idx in range(n_params):
        if np.isfinite(lb[idx]) and p0_internal[idx] < lb[idx]:
            p0_internal[idx] = lb[idx]
        if np.isfinite(ub[idx]) and p0_internal[idx] > ub[idx]:
            p0_internal[idx] = ub[idx]

    max_nfev = maxfev if maxfev is not None else kwargs.pop("max_nfev", None)
    result = scipy_optimize.least_squares(
        residuals,
        p0_internal,
        bounds=(lb, ub),
        method=method,
        max_nfev=max_nfev,
        **kwargs,
    )

    if not result.success:
        raise RuntimeError(f"circular curve fit failed: {result.message}")

    popt = wrap_params(result.x)

    _, s, vt = np.linalg.svd(result.jac, full_matrices=False)
    threshold = np.finfo(float).eps * max(result.jac.shape) * s[0] if s.size else 0.0
    s = s[s > threshold]
    vt = vt[: s.size]
    pcov = (
        np.dot(vt.T / (s**2), vt) if s.size else np.full((n_params, n_params), np.inf)
    )

    if not absolute_sigma and sigma_array is not None:
        dof = max(0, len(ydata) - n_params)
        if dof > 0:
            cost = 2.0 * result.cost
            pcov *= cost / dof

    return popt, pcov
