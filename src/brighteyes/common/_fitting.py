# Origin: VicidominiLab/s2ISM, src/s2ism/misalignment.py at 10bb5fc.
# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/FocusISM_lib.py at d799720.
# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Tools_lib.py at d799720.
# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/alignment.py at 821248e.
"""Gaussian models and fits of curves and images."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Final, SupportsFloat, cast

import numpy as np
import torch
from numpy.linalg import inv
from numpy.typing import NDArray
from scipy import optimize as scipy_optimize
from scipy.optimize import least_squares

from ._arrays import as_numpy
from ._device import select_device

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from numpy.typing import ArrayLike

Array = NDArray[Any]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

BATCHED_FIT_TOLERANCE: Final = 1e-10
TORCH_JIT_WARNING: Final = "`torch.jit.script` is deprecated"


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
    """Fit `f` to data by least squares, as `scipy.optimize.curve_fit` does.

    The fit can treat the data and some parameters as circular: the
    residuals wrap onto a circle, and so do the parameters that repeat with a
    period. It returns the best-fit parameters and their covariance.

    Parameters
    ----------
    f
        Model function, called as `f(xdata, *params)`.
    p0, sigma, absolute_sigma, bounds, maxfev
        As `scipy.optimize.curve_fit` reads them; `p0` is required.
    circular_curve_period
        Period onto which the residuals wrap; they do not wrap when it is
        `None`.
    circular_curve_center
        Centre of the interval the wrapped residuals fall in.
    circular_params
        The circular parameters: a dict from parameter index to period, or
        indices and `(index, period)` pairs. A parameter given by its index
        alone takes the width of its finite bounds as its period.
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


def fit_batched(
    model: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    y: torch.Tensor,
    initial: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    iterations: int = 100,
    device: str | torch.device = "auto",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit a model to many curves at once by least squares.

    Each row of `y` is an independent fit, whose parameters minimise the sum
    of squares of `model(x, parameters) - y` along the row within `lower` and
    `upper`. All fits run together as a damped Levenberg-Marquardt iteration:
    forward-mode differentiation of `model` gives each fit's Jacobian, and
    one batched `torch.linalg.solve_ex` solves the damped normal equations of
    every fit. A parameter at a bound that the step would push out of the
    bounds stays where it is, and the other parameters of its fit take the
    step; any step that still leaves the bounds is clipped to them. A fit
    stops once the gradient along each free parameter is below `1e-10` of the
    product of the residual's norm and that parameter's Jacobian column norm,
    or once a step it takes changes no parameter by more than `1e-10` of its
    size. A fit that has stopped leaves the batch, so the later iterations
    compute only the fits still running.

    It returns the parameters, one row per fit, and a boolean per fit that is
    `True` where the fit stopped that way. A fit that runs out of iterations,
    or whose data hold NaN, is `False` and keeps the last parameters it
    accepted. Everything runs in the dtype of `y`.

    Parameters
    ----------
    model
        Called as `model(x, parameters, rows)` with the parameters of the
        fits still running, shaped `(running, parameters)`, and `rows`, the
        index of each of them along `y`. It returns one curve per row of
        `parameters`. Each curve may depend only on its own row of parameters
        and on what the model keeps for that index, and the model must be
        built from differentiable torch operations.
    y
        The data, shaped `(fits, points)`.
    initial
        Starting parameters, one row per fit or one row for all of them.
    lower, upper
        Bounds of the parameters, broadcast against `initial`; an infinite
        bound leaves that side open.
    iterations
        Maximum number of steps.
    device
        Where to fit, as [`select_device`][brighteyes.common.select_device]
        reads it.
    """
    target = select_device(device)
    y = y.to(target)
    dtype = y.dtype
    x = x.to(target, dtype)
    lower = lower.to(target, dtype)
    upper = upper.to(target, dtype)
    fits, count = y.shape[0], initial.shape[-1]
    lower = lower.expand(fits, count)
    upper = upper.expand(fits, count)
    parameters = torch.clamp(
        initial.to(target, dtype).expand(fits, count), lower, upper
    )
    basis = torch.eye(count, dtype=dtype, device=target)
    damping = torch.full((fits,), 1e-3, dtype=dtype, device=target)
    rows = torch.arange(fits, device=target)
    fitted = parameters.clone()
    converged = torch.zeros(fits, dtype=torch.bool, device=target)

    for _ in range(iterations):

        def residual(
            values: torch.Tensor, rows: torch.Tensor = rows, y: torch.Tensor = y
        ) -> torch.Tensor:
            return model(x, values, rows) - y

        # each fit depends only on its own row, so one tangent per parameter
        # gives that column of every fit's Jacobian
        with warnings.catch_warnings():
            # the first forward-mode derivative of a process makes torch warn
            # about its own use of torch.jit.script, which no caller can act on
            warnings.filterwarnings(
                "ignore", message=TORCH_JIT_WARNING, category=FutureWarning
            )
            outputs = [
                torch.func.jvp(
                    residual, (parameters,), (basis[k].expand_as(parameters),)
                )
                for k in range(count)
            ]
        difference = outputs[0][0]
        jacobian = torch.stack([output[1] for output in outputs], dim=-1)
        cost = (difference**2).sum(dim=-1)
        gradient = (jacobian.mT @ difference[..., None])[..., 0]
        blocked = ((parameters <= lower) & (gradient > 0)) | (
            (parameters >= upper) & (gradient < 0)
        )
        normal = torch.where(
            blocked[..., :, None] | blocked[..., None, :], 0.0, jacobian.mT @ jacobian
        )
        scale = torch.diagonal(normal, dim1=-2, dim2=-1)
        scale = torch.maximum(
            scale, torch.finfo(dtype).eps * scale.amax(dim=-1, keepdim=True)
        )
        # a blocked parameter's row holds only its diagonal and a zero
        # gradient, so its step is exactly zero
        step, info = torch.linalg.solve_ex(
            normal + torch.diag_embed(damping[:, None] * scale + blocked.to(dtype)),
            -torch.where(blocked, 0.0, gradient)[..., None],
        )
        trial = torch.clamp(parameters + step[..., 0], lower, upper)
        trial_cost = (residual(trial) ** 2).sum(dim=-1)
        # near the minimum the cost changes only by rounding, so a step within
        # that rounding is taken and the fit keeps following the gradient
        accepted = (trial_cost <= cost * (1 + 4 * torch.finfo(dtype).eps)) & (info == 0)
        small_gradient = (
            torch.where(blocked, 0.0, gradient).abs()
            <= BATCHED_FIT_TOLERANCE * jacobian.norm(dim=-2) * cost.sqrt()[:, None]
        ).all(dim=-1)
        small_step = (
            (trial - parameters).abs()
            <= BATCHED_FIT_TOLERANCE * (BATCHED_FIT_TOLERANCE + parameters.abs())
        ).all(dim=-1)
        parameters = torch.where(accepted[:, None], trial, parameters)
        damping = torch.where(accepted, damping / 10, damping * 10)
        stopped = small_gradient | (accepted & small_step)
        if stopped.any():
            fitted[rows[stopped]] = parameters[stopped]
            converged[rows[stopped]] = True
            running = ~stopped
            rows, parameters, damping = (
                rows[running],
                parameters[running],
                damping[running],
            )
            y, lower, upper = y[running], lower[running], upper[running]
            if not len(rows):
                break
    fitted[rows] = parameters
    return fitted, converged
