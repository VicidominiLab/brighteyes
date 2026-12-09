# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/alignment.py at 821248e.
"""Fit decays convolved with an IRF, one histogram or one image at a time."""

from __future__ import annotations

import inspect
import warnings
from typing import (
    TYPE_CHECKING,
    Any,
    Final,
    SupportsFloat,
    SupportsInt,
    cast,
)

import numpy as np
import torch
from scipy import optimize as scipy_optimize

from ..common import (
    as_numpy,
    curve_fit_circular,
    estimate_lifetime_from_circular_mean,
    estimate_lifetime_from_decay_window,
    estimate_lifetime_from_log_fit,
    fit_batched,
    select_device,
    shift_linear,
)
from ._irf import estimate_irf_from_reference

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from numpy.typing import ArrayLike


def normalize_histogram_1d(x: ArrayLike, name: str = "histogram") -> np.ndarray:
    hist = as_numpy(x, dtype=float)
    total = hist.sum()
    if not np.isfinite(total) or total <= 0:
        warnings.warn(
            f"{name} has a non-positive or non-finite sum; returning zeros without normalization",
            RuntimeWarning,
            stacklevel=2,
        )
        return np.zeros_like(hist, dtype=float)
    # the sum is typed as Any, so is the ratio
    return cast("np.ndarray", hist / total)


def _wrap_to_period(
    x: ArrayLike, period: SupportsFloat, center: SupportsFloat = 0.0
) -> Any:
    period = float(period)
    center = float(center)
    return center + np.mod(np.asarray(x) - center + 0.5 * period, period) - 0.5 * period


def _model_data_binned_fast(
    t_base_ns: np.ndarray,
    dt_ns: float,
    nbin: int,
    period_ns: float,
    C: SupportsFloat,
    tau: SupportsFloat,
    shift_bins: SupportsFloat = 0.0,
) -> np.ndarray:
    C_norm = float(C)
    tau_ns = float(tau)
    shift_ns = float(shift_bins) * (period_ns / nbin)
    t_local_ns = t_base_ns - shift_ns

    t_start_ns = t_local_ns - 0.5 * dt_ns
    u0_ns = np.mod(t_start_ns, period_ns)
    u1_ns = u0_ns + dt_ns
    denom = 1.0 - np.exp(-period_ns / tau_ns)

    model_hist = np.empty(nbin, dtype=float)
    same_period = u1_ns <= period_ns

    model_hist[same_period] = (
        tau_ns
        * (np.exp(-u0_ns[same_period] / tau_ns) - np.exp(-u1_ns[same_period] / tau_ns))
        / denom
    )

    if np.any(~same_period):
        wrapped_u1_ns = u1_ns[~same_period] - period_ns
        first_leg = (
            tau_ns
            * (np.exp(-u0_ns[~same_period] / tau_ns) - np.exp(-period_ns / tau_ns))
            / denom
        )
        second_leg = tau_ns * (1.0 - np.exp(-wrapped_u1_ns / tau_ns)) / denom
        model_hist[~same_period] = first_leg + second_leg

    # numpy types the ratio of an array and its sum as Any
    return cast("np.ndarray", C_norm * model_hist / model_hist.sum())


def _cyclic_fft_convolve_centered(
    volume: ArrayLike, kernel: ArrayLike, kernel_fft: np.ndarray | None = None
) -> np.ndarray:
    volume_fft = np.fft.fft(np.asarray(volume, dtype=float))
    if kernel_fft is None:
        kernel_fft = np.fft.fft(np.asarray(kernel, dtype=float))
    conv = np.fft.ifft(volume_fft * kernel_fft)
    return np.fft.ifftshift(np.real(conv))


def fit_decay(
    t: ArrayLike,
    data: ArrayLike,
    period: SupportsFloat,
    ref: ArrayLike | None = None,
    tau_ref: SupportsFloat | str | None = None,
    irf: ArrayLike | None = None,
    C_ref: SupportsFloat = 1.0,
    irf_output: str = "original",
    shift_output: str | None = None,
    fit_type: str = "likelihood",
    mode: str = "irf_shift",
    initial_tau: SupportsFloat | None = None,
    initial_dT: SupportsFloat | None = None,
    initial_C: SupportsFloat | None = None,
    force_C_normalized: bool = False,
    irf_iterations: int = 30,
    eps: float = 1e-8,
    regularization: int = 3,
    model_fn: Callable[..., Any] | None = None,
    p0: ArrayLike | None = None,
    bounds: Sequence[ArrayLike] | None = None,
    parameter_names: Sequence[str] | None = None,
    param_names: Sequence[str] | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    amplitude_param: str = "C",
    delay_param: str = "dT",
    lifetime_param: str = "tau",
) -> dict[str, Any]:
    """
    Fit `data` using either `ref` and `tau_ref` or a directly provided `irf`.

    Return a dictionary with at least these entries:

    - `C`: fitted normalized amplitude
    - `tau_ref`: reference lifetime actually used for IRF estimation,
      in nanoseconds, or `None` when no reference lifetime was used
    - `dT`: fitted shift in bins
    - `dT_ns`: fitted shift in nanoseconds
    - `tau`: fitted lifetime in nanoseconds
    - `irf`: returned IRF according to `irf_output`
    - `fit`: fitted histogram
    - `cov`: covariance matrix from
      [`fit_decay_to_irf`][brighteyes.calibration.fit_decay_to_irf]
    - `irf_source`: `"estimated_from_ref"` or `"provided"`
    - `parameter_names`, `param_values`, `param_errors`, and
      `params`: generic parameter outputs for default and custom fits

    When requested, the dictionary also includes `ref_shifted` or
    `data_shifted`. Every histogram in it is normalized to unit sum; the
    unnormalized `data`, `ref` and `irf` histograms are not returned.

    Parameters
    ----------
    t, data, period
        Same units and meaning as in
        [`fit_decay_to_irf`][brighteyes.calibration.fit_decay_to_irf].
    ref
        Reference decay used to estimate the IRF through
        [`estimate_irf_from_reference`][brighteyes.calibration.estimate_irf_from_reference].
        When `irf` is not given, `tau_ref` can be provided explicitly or
        estimated from `ref`.
    tau_ref
        Lifetime of `ref` in nanoseconds. If omitted, it is estimated from
        `ref` with
        [`estimate_lifetime_from_log_fit`][brighteyes.common.estimate_lifetime_from_log_fit].
        String selectors are also accepted:

        - `"circmean"` uses
          [`estimate_lifetime_from_circular_mean`][brighteyes.common.estimate_lifetime_from_circular_mean]
        - `"birfi"` uses
          [`estimate_lifetime_from_decay_window`][brighteyes.common.estimate_lifetime_from_decay_window]
        - `"log"` uses
          [`estimate_lifetime_from_log_fit`][brighteyes.common.estimate_lifetime_from_log_fit]
    irf
        Directly provided IRF. When this is given, `tau_ref` is ignored.
    C_ref
        Reference amplitude used during IRF estimation from `ref`.
    fit_type
        Fitting backend used by
        [`fit_decay_to_irf`][brighteyes.calibration.fit_decay_to_irf].
        `"likelihood"` uses Poisson likelihood/deviance residuals and is
        recommended for low-count per-pixel histograms.
        `"curve_fit_circular"` keeps the circular-parameter sigma-weighted
        least-squares behavior, while `"curve_fit"` uses SciPy's standard
        `curve_fit`.
    irf_output
        Controls the returned `irf` in the result dictionary:

        - `"original"` returns the estimated IRF (if `ref` was used) or
          the provided IRF (if `irf` was used).
        - `"shifted"` returns that IRF after `shift_linear(..., dT)`.
    shift_output
        Optionally returns an additional shifted histogram:

        - `"ref"` or `"reference"` returns `ref_shifted` using `+dT`.
        - `"data"` returns `data_shifted` using `-dT`.
    model_fn, p0, bounds, parameter_names, model_kwargs
        Optional custom full-model fit configuration forwarded to
        [`fit_decay_to_irf`][brighteyes.calibration.fit_decay_to_irf].
        `model_fn` receives `(t, irf, period, *params)` and returns the
        fitted histogram.
    """
    parameter_names = _resolve_parameter_names_alias(parameter_names, param_names)
    t_ns = as_numpy(t, dtype=float)
    data_hist = as_numpy(data, dtype=float)

    if len(t_ns) == 0:
        raise ValueError("t must contain at least one sample")
    if len(t_ns) != len(data_hist):
        raise ValueError("t and data must have the same 1D length")

    period_ns = float(period)
    dt_ns = float(period_ns / len(t_ns))

    data_hist_norm = normalize_histogram_1d(data_hist, name="data")

    if (ref is None) == (irf is None):
        raise ValueError("provide exactly one of ref or irf")

    irf_output = str(irf_output).lower()
    if irf_output in {"estimated", "input", "provided", "unshifted"}:
        irf_output = "original"
    if irf_output not in {"original", "shifted"}:
        raise ValueError("irf_output must be 'original' or 'shifted'")

    if shift_output is not None:
        shift_output = str(shift_output).lower()
    if shift_output == "reference":
        shift_output = "ref"
    if shift_output not in {None, "ref", "data"}:
        raise ValueError("shift_output must be None, 'ref', 'reference', or 'data'")

    used_tau_reference_ns: float | None = None

    ref_hist_norm: np.ndarray | None
    if irf is None:
        # exactly one of ref and irf is given, checked above
        ref_hist = as_numpy(cast("ArrayLike", ref), dtype=float)
        if len(ref_hist) != len(t_ns):
            raise ValueError("t and ref must have the same 1D length")

        if tau_ref is None:
            tau_ref_mode = "log"
        elif isinstance(tau_ref, str):
            tau_ref_mode = tau_ref.strip().lower()
        else:
            tau_ref_mode = None

        if tau_ref_mode is None:
            # tau_ref_mode is None only when tau_ref is a number
            tau_reference_ns = float(cast("SupportsFloat", tau_ref))
        elif tau_ref_mode in {"log", "estimate_lifetime_from_log"}:
            tau_ref_result = estimate_lifetime_from_log_fit(
                data_hist=ref_hist,
                t_ns=t_ns,
                dt_ns=dt_ns,
                nbin=len(t_ns),
                period_ns=period_ns,
            )
            tau_reference_ns = tau_ref_result[0]
        elif tau_ref_mode in {"circmean", "estimate_lifetime_from_circmean"}:
            repetition_rate_MHz = 1e3 / period_ns
            t0_ns = float((int(np.argmax(ref_hist)) + 0.5) * dt_ns)
            tau_reference_ns = estimate_lifetime_from_circular_mean(
                ref_hist,
                t0_ns=t0_ns,
                repetition_rate_MHz=repetition_rate_MHz,
            )
        elif tau_ref_mode in {"birfi", "estimate_lifetime_from_birfi"}:
            tau_reference_ns = estimate_lifetime_from_decay_window(t_ns, ref_hist)
        else:
            try:
                # None selects the log estimator above, so tau_ref is not None
                tau_reference_ns = float(cast("SupportsFloat | str", tau_ref))
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    "tau_ref must be a float, None, 'log', 'circmean', or 'birfi'"
                ) from exc

        if tau_reference_ns is None:
            raise ValueError("unable to estimate tau_ref from ref")
        tau_reference_ns_array = np.asarray(tau_reference_ns, dtype=float)
        if tau_reference_ns_array.size != 1:
            raise ValueError("tau_ref estimator must return a scalar lifetime")
        tau_reference_ns = float(tau_reference_ns_array.reshape(-1)[0])
        if not np.isfinite(tau_reference_ns) or tau_reference_ns <= 0:
            raise ValueError("unable to estimate a valid positive tau_ref from ref")
        used_tau_reference_ns = tau_reference_ns

        ref_hist_norm = normalize_histogram_1d(ref_hist, name="ref")
        irf_hist = np.asarray(
            estimate_irf_from_reference(
                ref_hist_norm,
                t_ns,
                C_ref,
                tau_reference_ns,
                period_ns,
                iterations=irf_iterations,
                eps=eps,
                regularization=regularization,
            ),
            dtype=float,
        )
        irf_source = "estimated_from_ref"
    else:
        ref_hist_norm = None
        irf_hist = as_numpy(irf, dtype=float)
        if len(irf_hist) != len(t_ns):
            raise ValueError("t and irf must have the same 1D length")
        irf_source = "provided"

    irf_hist_norm = normalize_histogram_1d(irf_hist, name="irf")

    fit_result, fit_cov = fit_decay_to_irf(
        t_ns,
        data_hist,
        irf_hist_norm,
        period_ns,
        initial_tau=initial_tau,
        initial_dT=initial_dT,
        initial_C=initial_C,
        mode=mode,
        fit_type=fit_type,
        force_C_normalized=force_C_normalized,
        model_fn=model_fn,
        p0=p0,
        bounds=bounds,
        parameter_names=parameter_names,
        model_kwargs=model_kwargs,
        amplitude_param=amplitude_param,
        delay_param=delay_param,
        lifetime_param=lifetime_param,
    )

    dT_bins = float(fit_result["dT"])
    C_value = float(fit_result.get("C", np.nan))
    tau_ns = float(fit_result.get("tau", np.nan))
    param_values = np.asarray(fit_result.get("param_values", []), dtype=float)
    fit_is_valid = param_values.size > 0 and np.all(np.isfinite(param_values))

    returned_irf = irf_hist_norm.copy()
    if irf_output == "shifted" and fit_is_valid and np.isfinite(dT_bins):
        returned_irf = normalize_histogram_1d(
            shift_linear(returned_irf, dT_bins, cyclic=True),
            name="shifted irf",
        )
    elif irf_output == "shifted":
        returned_irf = np.zeros_like(irf_hist_norm, dtype=float)

    if fit_is_valid and fit_result.get("fit") is not None:
        fitted_hist = normalize_histogram_1d(
            fit_result["fit"],
            name="fit",
        )
    else:
        fitted_hist = np.zeros_like(data_hist_norm, dtype=float)

    result: dict[str, Any] = {
        "C": C_value,
        "tau_ref": used_tau_reference_ns,
        "dT": dT_bins,
        "dT_ns": dT_bins * dt_ns,
        "tau": tau_ns,
        "irf": returned_irf,
        "fit": fitted_hist,
        "cov": fit_cov,
        "irf_source": irf_source,
        "params": dict(fit_result.get("params", {})),
        "parameter_names": list(fit_result.get("parameter_names", [])),
        "param_names": list(fit_result.get("parameter_names", [])),
        "param_values": np.asarray(fit_result.get("param_values", []), dtype=float),
        "param_errors": np.asarray(fit_result.get("param_errors", []), dtype=float),
        "model_name": fit_result.get("model_name", callable_name(model_fn)),
    }

    if shift_output == "ref":
        if ref_hist_norm is None:
            raise ValueError("shift_output='ref' requires ref to be provided")
        if fit_is_valid and np.isfinite(dT_bins):
            result["ref_shifted"] = normalize_histogram_1d(
                shift_linear(ref_hist_norm, dT_bins, cyclic=True),
                name="shifted ref",
            )
        else:
            result["ref_shifted"] = np.zeros_like(ref_hist_norm, dtype=float)
    elif shift_output == "data":
        if fit_is_valid and np.isfinite(dT_bins):
            result["data_shifted"] = normalize_histogram_1d(
                shift_linear(data_hist_norm, -dT_bins, cyclic=True),
                name="shifted data",
            )
        else:
            result["data_shifted"] = np.zeros_like(data_hist_norm, dtype=float)

    return result


def irf_convolved_decay(
    t: ArrayLike,
    C: SupportsFloat,
    dT: SupportsFloat,
    tau: SupportsFloat,
    irf: ArrayLike,
    period: SupportsFloat,
    mode: str = "irf_shift",
) -> np.ndarray:
    """
    Convolve the mono-exponential model with a shifted IRF.

    Parameters
    ----------
    t
        Uniformly spaced time axis in nanoseconds, at least two samples long.
    C
        Normalized amplitude of the model.
    dT
        Shift in histogram bins. In `"irf_shift"` mode it shifts the IRF; in
        `"model_shift"` mode it shifts the mono-exponential model.
    tau
        Lifetime in nanoseconds.
    irf
        IRF histogram, as long as `t`.
    period
        Laser period in nanoseconds.
    mode
        `"irf_shift"` or `"model_shift"`.

    Raises
    ------
    ValueError
        If `t` and `irf` differ in length, `t` is too short or unevenly
        spaced, `mode` is unknown, or `irf` does not have a positive, finite
        sum.
    """
    t_ns = as_numpy(t, dtype=float)
    irf_hist = as_numpy(irf, dtype=float)
    period_ns = float(period)
    mode = str(mode)

    if len(t_ns) != len(irf_hist):
        raise ValueError("t and irf must have the same 1D length")
    if len(t_ns) < 2:
        raise ValueError("irf_convolved_decay requires at least two time samples")
    if mode not in {"model_shift", "irf_shift"}:
        raise ValueError(f"Unsupported mode: {mode}. Supported model_shift, irf_shift")

    dt_ns = float(t_ns[1] - t_ns[0])
    if not np.allclose(np.diff(t_ns), dt_ns):
        raise ValueError("irf_convolved_decay requires uniformly spaced t values")

    irf_sum = irf_hist.sum()
    if not np.isfinite(irf_sum) or irf_sum <= 0:
        raise ValueError("irf contains non-finite values or has non-positive sum")

    C_norm = float(C)
    dT_bins = float(dT)
    tau_ns = float(tau)
    nbin = len(t_ns)
    t_base_ns = t_ns - period_ns - (period_ns / 2.0)
    irf_hist = irf_hist / irf_sum

    if mode == "model_shift":
        pure_model_hist = _model_data_binned_fast(
            t_base_ns,
            dt_ns,
            nbin,
            period_ns,
            C_norm,
            tau_ns,
            shift_bins=dT_bins,
        )
        fit_irf_hist = irf_hist
        fit_irf_fft = np.fft.fft(fit_irf_hist)
    else:
        pure_model_hist = _model_data_binned_fast(
            t_base_ns,
            dt_ns,
            nbin,
            period_ns,
            C_norm,
            tau_ns,
        )
        fit_irf_hist = shift_linear(
            irf_hist,
            dT_bins,
            cyclic=True,
        )
        fit_irf_fft = None

    pure_model_hist = pure_model_hist / pure_model_hist.sum()
    fit_irf_hist = fit_irf_hist / fit_irf_hist.sum()

    return _cyclic_fft_convolve_centered(
        pure_model_hist,
        fit_irf_hist,
        kernel_fft=fit_irf_fft,
    )


def estimate_peak_shift(data: ArrayLike, irf: ArrayLike) -> float:
    """
    Estimate a direct circular shift seed from the data/IRF peak locations.

    The returned shift is wrapped to the public `[-nbin/2, nbin/2)` bin
    convention used by the fitting helpers.
    """
    data_hist = as_numpy(data, dtype=float)
    irf_hist = as_numpy(irf, dtype=float)

    if len(data_hist) != len(irf_hist):
        raise ValueError("data and irf must have the same 1D length")

    nbin = len(data_hist)
    data_peak_bin = int(np.argmax(data_hist))
    irf_peak_bin = int(np.argmax(irf_hist))

    return float(
        _wrap_to_period(
            data_peak_bin - irf_peak_bin,
            period=float(nbin),
            center=0.0,
        )
    )


def _nan_fit_result(
    parameter_names: Sequence[str] | None = None, dt_ns: SupportsFloat = np.nan
) -> tuple[dict[str, Any], np.ndarray]:
    if parameter_names is None:
        parameter_names = ["C", "dT", "tau"]
    parameter_names = list(parameter_names)
    values = np.full(len(parameter_names), np.nan, dtype=float)
    errors = np.full(len(parameter_names), np.nan, dtype=float)
    params = {name: value for name, value in zip(parameter_names, values)}
    result: dict[str, Any] = {
        "C": params.get("C", np.nan),
        "dT": params.get("dT", np.nan),
        "dT_ns": params.get("dT", np.nan) * float(dt_ns),
        "tau": params.get("tau", np.nan),
        "params": params,
        "parameter_names": parameter_names,
        "param_names": parameter_names,
        "param_values": values,
        "param_errors": errors,
        "fit": None,
    }
    return result, np.full(
        (len(parameter_names), len(parameter_names)), np.nan, dtype=float
    )


def _skip_fit_with_warning(
    histogram_name: str,
    parameter_names: Sequence[str] | None = None,
    dt_ns: SupportsFloat = np.nan,
) -> tuple[dict[str, Any], np.ndarray]:
    warnings.warn(
        f"{histogram_name} histogram has a non-positive or non-finite sum; "
        "skipping fit and returning NaNs",
        RuntimeWarning,
        stacklevel=3,
    )
    return _nan_fit_result(parameter_names=parameter_names, dt_ns=dt_ns)


def canonical_fit_type(fit_type: str) -> str:
    fit_type_aliases = {
        "likelihood": "likelihood",
        "poisson": "likelihood",
        "poisson_likelihood": "likelihood",
        "poisson-likelihood": "likelihood",
        "poisson_deviance": "likelihood",
        "mle": "likelihood",
        "curve_fit_circular": "curve_fit_circular",
        "curve-fit-circular": "curve_fit_circular",
        "circular_curve_fit": "curve_fit_circular",
        "circular": "curve_fit_circular",
        "curve_fit": "curve_fit",
        "curve-fit": "curve_fit",
        "weighted_ls": "curve_fit_circular",
        "weighted-least-squares": "curve_fit_circular",
        "weighted_least_squares": "curve_fit_circular",
        "neyman": "curve_fit_circular",
        "chi_square": "curve_fit_circular",
        "chisquare": "curve_fit_circular",
    }
    fit_type = str(fit_type).strip().lower()
    if fit_type not in fit_type_aliases:
        raise ValueError(
            "Unsupported fit_type: "
            f"{fit_type}. Supported likelihood, curve_fit_circular, curve_fit"
        )
    return fit_type_aliases[fit_type]


def _resolve_parameter_names_alias(
    parameter_names: Sequence[str] | None, param_names: Sequence[str] | None
) -> Sequence[str] | None:
    if param_names is None:
        return parameter_names
    if parameter_names is not None and list(parameter_names) != list(param_names):
        raise ValueError("parameter_names and param_names cannot disagree")
    return param_names


def _fit_initial_guess(
    initial_C: SupportsFloat | None,
    initial_dT: SupportsFloat | None,
    initial_tau: SupportsFloat | None,
) -> np.ndarray:
    initial_guess: list[Any] = [1.0, 0.0, 1.0]
    if initial_C is not None:
        initial_guess[0] = initial_C
    if initial_dT is not None:
        initial_guess[1] = initial_dT
    if initial_tau is not None:
        initial_guess[2] = initial_tau
    return np.asarray(initial_guess, dtype=float)


def callable_name(callable_obj: Callable[..., Any] | None) -> str:
    if callable_obj is None:
        return "single_exponential"
    # getattr with a default is typed as Any, and these attributes are strings
    return cast(
        "str",
        getattr(
            callable_obj,
            "__qualname__",
            getattr(callable_obj, "__name__", callable_obj.__class__.__name__),
        ),
    )


def _infer_model_parameter_names(
    model_fn: Callable[..., Any] | None, n_params: int
) -> list[str] | None:
    try:
        # a None model_fn raises TypeError, handled below
        signature = inspect.signature(cast("Callable[..., Any]", model_fn))
    except (TypeError, ValueError):
        return None

    positional = [
        param
        for param in signature.parameters.values()
        if param.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    inferred = [param.name for param in positional[3:]]
    if len(inferred) == int(n_params):
        return inferred
    return None


def _normalize_parameter_names(
    parameter_names: Iterable[str] | None,
    n_params: int,
    model_fn: Callable[..., Any] | None = None,
) -> list[str]:
    n_params = int(n_params)
    if parameter_names is None:
        if model_fn is None and n_params == 3:
            parameter_names = ["C", "dT", "tau"]
        else:
            parameter_names = _infer_model_parameter_names(model_fn, n_params)
            if parameter_names is None:
                parameter_names = [f"p{idx}" for idx in range(n_params)]

    parameter_names = [str(name) for name in parameter_names]
    if len(parameter_names) != n_params:
        raise ValueError(
            f"parameter_names must contain {n_params} names, got {len(parameter_names)}"
        )
    if len(set(parameter_names)) != len(parameter_names):
        raise ValueError("parameter_names must not contain duplicates")
    return parameter_names


def resolve_fit_setup(
    model_fn: Callable[..., Any] | None,
    p0: ArrayLike | None,
    parameter_names: Iterable[str] | None,
    initial_C: SupportsFloat | None,
    initial_dT: SupportsFloat | None,
    initial_tau: SupportsFloat | None,
) -> tuple[np.ndarray, list[str]]:
    if p0 is None:
        if model_fn is not None:
            raise ValueError("p0 is required when model_fn is provided")
        p0_array = _fit_initial_guess(initial_C, initial_dT, initial_tau)
    else:
        p0_array = as_numpy(p0, dtype=float)

    if p0_array.ndim != 1 or p0_array.size == 0:
        raise ValueError("p0 must be a non-empty 1D sequence")
    if not np.all(np.isfinite(p0_array)):
        raise ValueError("p0 must contain only finite values")

    names = _normalize_parameter_names(
        parameter_names,
        len(p0_array),
        model_fn=model_fn,
    )
    return p0_array.astype(float, copy=True), names


def _normalize_fit_bounds(
    bounds: Sequence[ArrayLike] | None,
    n_params: int,
    parameter_names: Sequence[str],
    nbin: int,
    tau_lower_bound: SupportsFloat,
    tau_upper_bound: SupportsFloat,
    amplitude_param: str = "C",
    delay_param: str = "dT",
    lifetime_param: str = "tau",
) -> tuple[np.ndarray, np.ndarray]:
    n_params = int(n_params)
    if bounds is None:
        lb = np.full(n_params, -np.inf, dtype=float)
        ub = np.full(n_params, np.inf, dtype=float)
    else:
        lower, upper = bounds
        lb = np.broadcast_to(np.asarray(lower, dtype=float), (n_params,)).copy()
        ub = np.broadcast_to(np.asarray(upper, dtype=float), (n_params,)).copy()

    if np.any(lb > ub):
        raise ValueError("each lower bound must be <= the corresponding upper bound")

    for idx, name in enumerate(parameter_names):
        if name == amplitude_param and not np.isfinite(lb[idx]):
            lb[idx] = 0.0
        if name == delay_param:
            if not np.isfinite(lb[idx]):
                lb[idx] = -float(nbin) / 2.0
            if not np.isfinite(ub[idx]):
                ub[idx] = float(nbin) / 2.0
        if name == lifetime_param:
            if not np.isfinite(lb[idx]):
                lb[idx] = float(tau_lower_bound)
            if not np.isfinite(ub[idx]):
                ub[idx] = float(tau_upper_bound)

    return lb, ub


def _fit_active_state(
    p0: ArrayLike,
    bounds: Sequence[ArrayLike],
    parameter_names: Sequence[str],
    force_C_normalized: bool,
    amplitude_param: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p0 = np.asarray(p0, dtype=float).copy()
    lb, ub = bounds
    lb = np.asarray(lb, dtype=float).copy()
    ub = np.asarray(ub, dtype=float).copy()
    active_mask = np.ones(p0.shape, dtype=bool)

    if force_C_normalized and amplitude_param in parameter_names:
        amp_idx = parameter_names.index(amplitude_param)
        p0[amp_idx] = 1.0
        active_mask[amp_idx] = False

    for idx in range(p0.size):
        if np.isfinite(lb[idx]) and p0[idx] < lb[idx]:
            p0[idx] = lb[idx]
        if np.isfinite(ub[idx]) and p0[idx] > ub[idx]:
            p0[idx] = ub[idx]

    if not np.any(active_mask):
        raise ValueError("at least one parameter must remain free during fitting")

    return p0, lb, ub, active_mask


def _expand_active_params(
    active_params: ArrayLike, p0_full: ArrayLike, active_mask: ArrayLike
) -> np.ndarray:
    params = np.asarray(p0_full, dtype=float).copy()
    params[np.asarray(active_mask, dtype=bool)] = np.asarray(active_params, dtype=float)
    return params


def _expand_active_covariance(
    cov_active: ArrayLike, active_mask: ArrayLike
) -> np.ndarray:
    active_mask = np.asarray(active_mask, dtype=bool)
    cov = np.full((active_mask.size, active_mask.size), np.nan, dtype=float)
    cov_active = np.asarray(cov_active, dtype=float)
    active_indices = np.flatnonzero(active_mask)
    if cov_active.shape == (active_indices.size, active_indices.size):
        cov[np.ix_(active_indices, active_indices)] = cov_active
    return cov


def _fit_param_errors(covariance: ArrayLike, n_params: int) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=float)
    errors = np.full(int(n_params), np.nan, dtype=float)
    if covariance.shape != (int(n_params), int(n_params)):
        return errors
    diag = np.diag(covariance)
    valid = np.isfinite(diag) & (diag >= 0)
    errors[valid] = np.sqrt(diag[valid])
    return errors


def _evaluate_fit_model(
    model_function: Callable[..., Any],
    t_ns: np.ndarray,
    params: np.ndarray,
    expected_len: int,
    invalid_fill: SupportsFloat | None = None,
) -> np.ndarray | None:
    try:
        model = as_numpy(model_function(t_ns, *params), dtype=float)
    # a user-supplied model may raise anything; treat it as an invalid fit
    except Exception:  # noqa: BLE001
        if invalid_fill is None:
            return None
        return np.full(int(expected_len), float(invalid_fill), dtype=float)

    if model.shape != (int(expected_len),):
        if invalid_fill is None:
            return None
        return np.full(int(expected_len), float(invalid_fill), dtype=float)
    if not np.all(np.isfinite(model)):
        if invalid_fill is None:
            return None
        return np.full(int(expected_len), float(invalid_fill), dtype=float)
    if np.any(model < 0):
        model = np.clip(model, 0.0, None)
    if float(np.sum(model)) <= 0:
        if invalid_fill is None:
            return None
        return np.full(int(expected_len), float(invalid_fill), dtype=float)
    return model


def _default_fit_model_function(
    t_base_ns: np.ndarray,
    dt_ns: float,
    nbin: int,
    period_ns: float,
    fit_irf_hist_norm: np.ndarray,
    fit_irf_fft: np.ndarray | None,
    mode: str,
) -> Callable[..., Any]:
    def fit_model_numpy(
        _t_ns_fit: np.ndarray,
        C_norm: SupportsFloat,
        dT_bins: SupportsFloat,
        tau_ns: SupportsFloat,
    ) -> np.ndarray:
        shift_bins = dT_bins if mode == "model_shift" else 0.0
        pure_model_hist = _model_data_binned_fast(
            t_base_ns,
            dt_ns,
            nbin,
            period_ns,
            1.0,
            tau_ns,
            shift_bins=shift_bins,
        )
        if mode == "irf_shift":
            fit_irf_hist = shift_linear(
                fit_irf_hist_norm,
                dT_bins,
                cyclic=True,
            )
            kernel_fft = None
        else:
            fit_irf_hist = fit_irf_hist_norm
            kernel_fft = fit_irf_fft

        model = _cyclic_fft_convolve_centered(
            pure_model_hist / pure_model_hist.sum(),
            fit_irf_hist / fit_irf_hist.sum(),
            kernel_fft=kernel_fft,
        )
        return float(C_norm) * model

    return fit_model_numpy


def _custom_fit_model_function(
    model_fn: Callable[..., Any],
    irf_hist_norm: np.ndarray,
    period_ns: float,
    model_kwargs: Mapping[str, Any] | None,
) -> Callable[..., Any]:
    model_kwargs = {} if model_kwargs is None else dict(model_kwargs)

    def fit_model_numpy(t_ns_fit: np.ndarray, *params: float) -> Any:
        return model_fn(
            t_ns_fit,
            irf_hist_norm,
            period_ns,
            *params,
            **model_kwargs,
        )

    return fit_model_numpy


def _prepare_fit_irf(
    data_hist_norm: np.ndarray,
    irf_hist_norm: np.ndarray,
    initial_dT: SupportsFloat | None,
) -> tuple[np.ndarray, SupportsFloat, float | None]:
    """Optionally pre-shift the IRF so the optimizer fits a small residual dT."""
    if initial_dT is not None:
        return irf_hist_norm, initial_dT, None

    dT_seed_bins = estimate_peak_shift(data_hist_norm, irf_hist_norm)
    fit_irf_hist_norm = shift_linear(irf_hist_norm, dT_seed_bins, cyclic=True)
    fit_irf_hist_norm = fit_irf_hist_norm / fit_irf_hist_norm.sum()
    return fit_irf_hist_norm, 0.0, dT_seed_bins


def _full_fit_bounds(
    nbin: int, tau_lower_bound: float, tau_upper_bound: float
) -> tuple[list[float], list[float]]:
    return (
        [0.0, -nbin / 2, tau_lower_bound],
        [np.inf, nbin / 2, tau_upper_bound],
    )


def _fixed_c_fit_bounds(
    nbin: int, tau_lower_bound: float, tau_upper_bound: float
) -> tuple[list[float], list[float]]:
    return (
        [-nbin / 2, tau_lower_bound],
        [nbin / 2, tau_upper_bound],
    )


def _expand_fixed_c_fit(
    popt_fixed_c: np.ndarray, cov_fixed_c: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    popt = np.array([1.0, popt_fixed_c[0], popt_fixed_c[1]], dtype=float)
    cov = np.full((3, 3), np.nan, dtype=float)
    cov[1:, 1:] = cov_fixed_c
    return popt, cov


def _poisson_deviance_residual(
    observed_counts: ArrayLike, model_counts: ArrayLike
) -> np.ndarray:
    observed = np.asarray(observed_counts, dtype=float)
    model = np.clip(np.asarray(model_counts, dtype=float), 1e-12, None)

    deviance = model.copy()
    positive_counts = observed > 0
    deviance[positive_counts] = observed[positive_counts] * np.log(
        observed[positive_counts] / model[positive_counts]
    ) - (observed[positive_counts] - model[positive_counts])
    deviance = np.maximum(deviance, 0.0)
    # numpy types the product of two arrays as Any
    return cast("np.ndarray", np.sign(observed - model) * np.sqrt(2.0 * deviance))


def _covariance_from_least_squares(
    result: Any, n_observations: int, n_params: int, scale_by_cost: bool = False
) -> np.ndarray:
    _, s, vt = np.linalg.svd(result.jac, full_matrices=False)
    threshold = np.finfo(float).eps * max(result.jac.shape) * s[0] if s.size else 0.0
    s = s[s > threshold]
    vt = vt[: s.size]
    pcov = (
        np.dot(vt.T / (s**2), vt) if s.size else np.full((n_params, n_params), np.inf)
    )
    if scale_by_cost:
        dof = max(0, n_observations - n_params)
        if dof > 0:
            pcov *= 2.0 * result.cost / dof
    return pcov


def _run_poisson_fit(
    fit_model_numpy: Callable[..., Any],
    t_ns: np.ndarray,
    data_hist: np.ndarray,
    data_sum: float,
    p0_full: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    active_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    p0_active = np.asarray(p0_full, dtype=float)[active_mask]
    lb_active = np.asarray(lb, dtype=float)[active_mask]
    ub_active = np.asarray(ub, dtype=float)[active_mask]

    def residual(active_params: np.ndarray) -> np.ndarray:
        params = _expand_active_params(active_params, p0_full, active_mask)
        model = _evaluate_fit_model(
            fit_model_numpy,
            t_ns,
            params,
            expected_len=len(data_hist),
        )
        if model is None:
            return np.full_like(data_hist, 1e12, dtype=float)
        model_counts = data_sum * np.clip(model, 1e-12, None)
        return _poisson_deviance_residual(
            observed_counts=data_hist,
            model_counts=model_counts,
        )

    result = scipy_optimize.least_squares(
        residual,
        p0_active,
        bounds=(lb_active, ub_active),
        max_nfev=600000,
    )
    if not result.success:
        raise RuntimeError(f"poisson fit failed: {result.message}")

    cov_active = _covariance_from_least_squares(
        result,
        n_observations=len(data_hist),
        n_params=len(p0_active),
        scale_by_cost=False,
    )
    return (
        _expand_active_params(result.x, p0_full, active_mask),
        _expand_active_covariance(cov_active, active_mask),
    )


def _run_curve_fit(
    fit_type: str,
    model_function: Callable[..., Any],
    t_ns: np.ndarray,
    data_hist_norm: np.ndarray,
    sigma: np.ndarray,
    p0: np.ndarray,
    bounds: tuple[np.ndarray, np.ndarray],
    circular_params: dict[int, float],
    circular_curve_period: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if fit_type == "curve_fit_circular":
        return curve_fit_circular(
            model_function,
            t_ns,
            data_hist_norm,
            sigma=sigma,
            p0=p0,
            bounds=bounds,
            circular_params=circular_params,
            circular_curve_period=circular_curve_period,
            maxfev=600000,
        )
    if fit_type == "curve_fit":
        # scipy is not typed
        return cast(
            "tuple[np.ndarray, np.ndarray]",
            scipy_optimize.curve_fit(
                model_function,
                t_ns,
                data_hist_norm,
                sigma=sigma,
                p0=p0,
                bounds=bounds,
                maxfev=600000,
            ),
        )
    raise ValueError(
        f"Unsupported fit_type: {fit_type}. Supported curve_fit_circular, curve_fit"
    )


def _run_weighted_least_squares_fit(
    fit_model_numpy: Callable[..., Any],
    t_ns: np.ndarray,
    data_hist: np.ndarray,
    data_hist_norm: np.ndarray,
    data_sum: float,
    p0_full: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    active_mask: np.ndarray,
    fit_type: str,
    circular_params: dict[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    sigma = np.sqrt(np.clip(data_hist, 1.0, None)) / data_sum
    p0_active = np.asarray(p0_full, dtype=float)[active_mask]
    lb_active = np.asarray(lb, dtype=float)[active_mask]
    ub_active = np.asarray(ub, dtype=float)[active_mask]
    active_indices = np.flatnonzero(active_mask)
    active_index_lookup = {
        int(full_idx): int(active_idx)
        for active_idx, full_idx in enumerate(active_indices)
    }
    circular_active = {
        active_index_lookup[full_idx]: period
        for full_idx, period in circular_params.items()
        if full_idx in active_index_lookup
    }

    def fit_model_active(
        t_ns_fit: np.ndarray, *active_params: float
    ) -> np.ndarray | None:
        params = _expand_active_params(active_params, p0_full, active_mask)
        return _evaluate_fit_model(
            fit_model_numpy,
            t_ns_fit,
            params,
            expected_len=len(data_hist_norm),
            invalid_fill=1e12,
        )

    popt_active, cov_active = _run_curve_fit(
        fit_type,
        fit_model_active,
        t_ns,
        data_hist_norm,
        sigma,
        p0_active,
        (lb_active, ub_active),
        circular_params=circular_active,
    )
    return (
        _expand_active_params(popt_active, p0_full, active_mask),
        _expand_active_covariance(cov_active, active_mask),
    )


def _restore_seeded_dT(
    popt: np.ndarray, dT_seed_bins: float | None, nbin: int
) -> np.ndarray:
    if dT_seed_bins is None:
        return popt

    popt = np.asarray(popt, dtype=float).copy()
    popt[1] = float(
        _wrap_to_period(
            dT_seed_bins + popt[1],
            period=float(nbin),
            center=0.0,
        )
    )
    return popt


def fit_decay_to_irf(
    t: ArrayLike,
    data: ArrayLike,
    irf: ArrayLike,
    period: SupportsFloat,
    initial_tau: SupportsFloat | None = None,
    initial_dT: SupportsFloat | None = None,
    initial_C: SupportsFloat | None = None,
    irf_min: SupportsFloat = 1e-5,
    mode: str = "irf_shift",
    fit_type: str = "likelihood",
    force_C_normalized: bool = False,
    model_fn: Callable[..., Any] | None = None,
    p0: ArrayLike | None = None,
    bounds: Sequence[ArrayLike] | None = None,
    parameter_names: Sequence[str] | None = None,
    param_names: Sequence[str] | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    amplitude_param: str = "C",
    delay_param: str = "dT",
    lifetime_param: str = "tau",
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Fit `data` with [`irf_convolved_decay`][brighteyes.calibration.irf_convolved_decay].

    Return the result dictionary and the covariance matrix of the fitted
    parameters. The dictionary holds `C`, `dT` (in bins), `dT_ns` and `tau`
    (in nanoseconds), the fitted parameters by name in `params`, their values
    and errors in `param_values` and `param_errors`, their names in
    `parameter_names`, and the fitted histogram in `fit`. The returned `C`
    is a normalized 0 to 1 amplitude, because the data and the IRF are each
    normalized by their sum. When `data` or `irf` has a non-positive or
    non-finite sum, the fit is skipped with a `RuntimeWarning` and every value
    is NaN.

    When `initial_dT` is `None`, the fitter first pre-shifts the IRF by a
    direct peak-based seed and then fits only the residual shift around
    zero. This avoids the circular-boundary trap near `+-nbin/2` while
    keeping the returned `dT` in the same convention. When `initial_dT` is
    provided, it is used directly as the initial guess for `dT`.

    Parameters
    ----------
    t
        Uniformly spaced time axis in nanoseconds, at least two samples long.
    period
        Laser period in nanoseconds.
    initial_tau
        Initial guess for the lifetime, in nanoseconds.
    initial_dT
        Initial guess for the shift, in bins.
    irf_min
        Lower bound of the fitted lifetime; it must be positive.
    mode
        `"irf_shift"` or `"model_shift"`, as in
        [`irf_convolved_decay`][brighteyes.calibration.irf_convolved_decay].
    fit_type
        `"likelihood"`, `"curve_fit_circular"`, or `"curve_fit"`.
        `"likelihood"` uses a Poisson likelihood/deviance fit and is
        recommended for per-pixel low-count histograms because it avoids the
        downward lifetime bias of observed-count chi-square weights. The
        curve-fit modes keep the historical sigma-weighted least-squares
        behavior.
    force_C_normalized
        If `True`, keep `C` fixed to `1.0` and fit only `dT` and `tau`.
    model_fn
        Custom model. The callable must follow
        `model_fn(t, irf, period, *params, **model_kwargs)` and return a 1D
        fitted histogram in the same normalized units as `data / data.sum()`.
        `p0` is required for custom models.

    Raises
    ------
    ValueError
        If `t`, `data` and `irf` differ in length, `t` is too short or
        unevenly spaced, `mode` or `fit_type` is unknown, `irf_min` is not
        positive, or a custom model is given without `p0`.
    """
    parameter_names = _resolve_parameter_names_alias(parameter_names, param_names)
    t_ns = as_numpy(t, dtype=float)
    data_hist = as_numpy(data, dtype=float)
    irf_hist = as_numpy(irf, dtype=float)
    custom_model = model_fn is not None

    if len(t_ns) != len(data_hist) or len(t_ns) != len(irf_hist):
        raise ValueError("t, data, and irf must have the same 1D length")
    if len(t_ns) < 2:
        raise ValueError("fit_decay_to_irf requires at least two time samples")
    if not custom_model and mode not in {"model_shift", "irf_shift"}:
        raise ValueError(f"Unsupported mode: {mode}. Supported model_shift, irf_shift")
    dt_ns = float(t_ns[1] - t_ns[0])
    if not np.allclose(np.diff(t_ns), dt_ns):
        raise ValueError("fit_decay_to_irf requires uniformly spaced t values")

    data_sum = data_hist.sum()
    irf_sum = irf_hist.sum()

    if not np.isfinite(data_sum) or data_sum <= 0:
        return _skip_fit_with_warning("data")
    if not np.isfinite(irf_sum) or irf_sum <= 0:
        return _skip_fit_with_warning("irf")

    nbin = len(t_ns)
    period_ns = float(period)
    t_base_ns = t_ns - period_ns - (period_ns / 2.0)
    tau_lower_bound = float(irf_min)
    if tau_lower_bound <= 0:
        raise ValueError("irf_min must be positive")

    fit_type = canonical_fit_type(fit_type)

    data_hist_norm = data_hist / data_sum
    irf_hist_norm = irf_hist / irf_sum
    tau_upper_bound = t_ns.max()

    if custom_model:
        p0_full, resolved_parameter_names = resolve_fit_setup(
            model_fn,
            p0,
            parameter_names,
            initial_C,
            initial_dT,
            initial_tau,
        )
        dT_seed_bins = None
        fit_model_numpy = _custom_fit_model_function(
            # custom_model is true only when model_fn is not None
            cast("Callable[..., Any]", model_fn),
            irf_hist_norm,
            period_ns,
            model_kwargs,
        )
    else:
        seed_initial_dT = initial_dT
        if p0 is not None:
            p0_array = as_numpy(p0, dtype=float)
            if p0_array.size > 1:
                seed_initial_dT = float(p0_array[1])
        fit_irf_hist_norm, fit_initial_dT, dT_seed_bins = _prepare_fit_irf(
            data_hist_norm,
            irf_hist_norm,
            seed_initial_dT,
        )
        p0_full, resolved_parameter_names = resolve_fit_setup(
            None,
            p0,
            parameter_names,
            initial_C,
            fit_initial_dT,
            initial_tau,
        )
        fit_irf_fft = np.fft.fft(fit_irf_hist_norm) if mode == "model_shift" else None
        fit_model_numpy = _default_fit_model_function(
            t_base_ns,
            dt_ns,
            nbin,
            period_ns,
            fit_irf_hist_norm,
            fit_irf_fft,
            mode,
        )

    lb, ub = _normalize_fit_bounds(
        bounds,
        len(p0_full),
        resolved_parameter_names,
        nbin,
        tau_lower_bound,
        tau_upper_bound,
        amplitude_param=amplitude_param,
        delay_param=delay_param,
        lifetime_param=lifetime_param,
    )
    p0_full, lb, ub, active_mask = _fit_active_state(
        p0_full,
        (lb, ub),
        resolved_parameter_names,
        force_C_normalized,
        amplitude_param,
    )

    circular_params: dict[int, float] = {}
    if delay_param in resolved_parameter_names:
        delay_idx = resolved_parameter_names.index(delay_param)
        if np.isfinite(lb[delay_idx]) and np.isfinite(ub[delay_idx]):
            circular_params[delay_idx] = float(ub[delay_idx] - lb[delay_idx])

    if fit_type == "likelihood":
        popt, cov = _run_poisson_fit(
            fit_model_numpy,
            t_ns,
            data_hist,
            data_sum,
            p0_full,
            lb,
            ub,
            active_mask,
        )
    else:
        popt, cov = _run_weighted_least_squares_fit(
            fit_model_numpy,
            t_ns,
            data_hist,
            data_hist_norm,
            data_sum,
            p0_full,
            lb,
            ub,
            active_mask,
            fit_type,
            circular_params,
        )

    if not custom_model:
        popt = _restore_seeded_dT(popt, dT_seed_bins, nbin)

    param_errors = _fit_param_errors(cov, len(popt))
    params = {
        name: float(value)
        for name, value in zip(resolved_parameter_names, np.asarray(popt, dtype=float))
    }

    if custom_model:
        fitted_hist = _evaluate_fit_model(
            fit_model_numpy,
            t_ns,
            popt,
            expected_len=len(t_ns),
        )
    else:
        fitted_hist = irf_convolved_decay(
            t_ns,
            params.get(amplitude_param, np.nan),
            params.get(delay_param, np.nan),
            params.get(lifetime_param, np.nan),
            irf=irf_hist_norm,
            period=period_ns,
            mode=mode,
        )
    if fitted_hist is not None:
        fitted_hist = np.asarray(fitted_hist, dtype=float)

    delay_value = params.get(delay_param, np.nan)
    result: dict[str, Any] = {
        "C": params.get(amplitude_param, np.nan),
        "dT": delay_value,
        "dT_ns": delay_value * dt_ns,
        "tau": params.get(lifetime_param, np.nan),
        "params": params,
        "parameter_names": list(resolved_parameter_names),
        "param_names": list(resolved_parameter_names),
        "param_values": np.asarray(popt, dtype=float),
        "param_errors": param_errors,
        "fit": fitted_hist,
        "model_name": callable_name(model_fn),
    }
    return result, cov


def _fit_map_covariance_errors(covariance: ArrayLike) -> np.ndarray:
    covariance = np.asarray(covariance, dtype=float)
    errors = np.full(3, np.nan, dtype=float)
    if covariance.shape != (3, 3):
        return errors

    diag = np.diag(covariance)
    valid = np.isfinite(diag) & (diag >= 0)
    errors[valid] = np.sqrt(diag[valid])
    return errors


def _fit_map_one_pixel(
    flat_idx: int,
    hist: ArrayLike,
    nx: int,
    t: ArrayLike,
    irf: ArrayLike,
    period: SupportsFloat,
    initial_tau: SupportsFloat | None,
    initial_dT: SupportsFloat | None,
    initial_C: SupportsFloat | None,
    mode: str,
    fit_type: str,
    force_C_normalized: bool,
    model_fn: Callable[..., Any] | None,
    p0: ArrayLike | None,
    bounds: Sequence[ArrayLike] | None,
    parameter_names: Sequence[str] | None,
    param_names: Sequence[str] | None,
    model_kwargs: Mapping[str, Any] | None,
    amplitude_param: str,
    delay_param: str,
    lifetime_param: str,
    catch_exceptions: bool,
) -> tuple[int, int, np.ndarray, np.ndarray]:
    y = int(flat_idx // nx)
    x = int(flat_idx % nx)
    hist = np.asarray(hist, dtype=float)

    try:
        fit_res, _cov = fit_decay_to_irf(
            t=t,
            data=hist,
            irf=irf,
            period=period,
            initial_tau=initial_tau,
            initial_dT=initial_dT,
            initial_C=initial_C,
            mode=mode,
            fit_type=fit_type,
            force_C_normalized=force_C_normalized,
            model_fn=model_fn,
            p0=p0,
            bounds=bounds,
            parameter_names=parameter_names,
            param_names=param_names,
            model_kwargs=model_kwargs,
            amplitude_param=amplitude_param,
            delay_param=delay_param,
            lifetime_param=lifetime_param,
        )
        errors = np.asarray(fit_res.get("param_errors", []), dtype=float)
        return (
            y,
            x,
            np.asarray(fit_res["param_values"], dtype=float),
            errors,
        )
    except Exception:
        if not catch_exceptions:
            raise
        resolved_names = _resolve_parameter_names_alias(parameter_names, param_names)
        param_count = len(resolved_names) if resolved_names is not None else 3
        return (
            y,
            x,
            np.full(param_count, np.nan, dtype=float),
            np.full(param_count, np.nan, dtype=float),
        )


# in bins of dT: a fit that rests on a corner ends well within the first of
# its whole bin, and the second is small enough to stay beside the corner while
# changing the cost by far more than its rounding
_CORNER_DISTANCE: Final = 1e-3
_CORNER_NUDGE: Final = 1e-6
# a fit this close to a corner stopped on it, where one farther away, such as
# dT 2.0005, can sit in a smooth minimum beside it
_CORNER_STALL: Final = 1e-8
# the memory of a batched fit grows with its pixels, about 63 kB each at 91
# bins on the CPU, so a large image is fitted a block of pixels at a time
_PIXELS_PER_BLOCK: Final = 8192
# a GPU pays a fixed cost for each iteration of a block, so it fits larger
# blocks, which its memory holds
_PIXELS_PER_BLOCK_CUDA: Final = 65536


def _shift_cyclic(histograms: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    # shift_linear with cyclic=True, written in torch so it differentiates in shift
    bins = histograms.shape[-1]
    position = torch.arange(bins, dtype=shift.dtype, device=shift.device) - shift
    start = torch.floor(position)
    weight = position - start
    index = start.to(torch.int64) % bins
    source = histograms.expand(position.shape)
    return (1.0 - weight) * source.gather(-1, index) + weight * source.gather(
        -1, (index + 1) % bins
    )


def _binned_decay(
    start: torch.Tensor, width: float, period: float, lifetime: torch.Tensor
) -> torch.Tensor:
    begin = torch.remainder(start, period)
    end = begin + width
    # a bin that crosses the end of the period continues at its start
    within = torch.exp(-begin / lifetime) - torch.exp(
        -torch.clamp(end, max=period) / lifetime
    )
    wrapped = 1.0 - torch.exp(-torch.clamp(end - period, min=0.0) / lifetime)
    decay = lifetime * (within + wrapped) / (1.0 - torch.exp(-period / lifetime))
    return decay / decay.sum(dim=-1, keepdim=True)


def _decay_residuals(
    counts: torch.Tensor,
    kernel: torch.Tensor,
    start: torch.Tensor,
    width: float,
    period: float,
    mode: str,
    fit_type: str,
    fixed: torch.Tensor,
    free: torch.Tensor,
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return the residuals `fit_decay_to_irf` minimises, for many histograms at once.

    Row `i` of the returned function's argument holds the free parameters of
    the fit of row `i` of `counts`, in the columns `free` of `fixed`, which
    holds every parameter of each fit.
    """
    bins = counts.shape[-1]
    sums = counts.sum(dim=-1, keepdim=True)

    def expected(values: torch.Tensor) -> torch.Tensor:
        full = fixed.index_copy(-1, free, values)
        amplitude, shift, lifetime = full[:, :1], full[:, 1:2], full[:, 2:]
        if mode == "model_shift":
            decay = _binned_decay(
                start - shift * (period / bins), width, period, lifetime
            )
            shifted = kernel
        else:
            decay = _binned_decay(start, width, period, lifetime)
            shifted = _shift_cyclic(kernel, shift)
            shifted = shifted / shifted.sum(dim=-1, keepdim=True)
        convolved = torch.fft.irfft(
            torch.fft.rfft(decay) * torch.fft.rfft(shifted), n=bins
        )
        # the roll of np.fft.ifftshift, which the fit of one histogram applies
        return amplitude * torch.roll(convolved, -(bins // 2), dims=-1)

    if fit_type == "likelihood":
        positive = counts > 0
        observed = torch.where(positive, counts, 1.0)

        def deviance(values: torch.Tensor) -> torch.Tensor:
            model = torch.clamp(
                sums * torch.clamp(expected(values), min=1e-12), min=1e-12
            )
            deviance = torch.where(
                positive, counts * torch.log(observed / model) - (counts - model), model
            )
            # a zero deviance would give its square root an infinite derivative
            deviance = torch.clamp(deviance, min=torch.finfo(model.dtype).tiny)
            return torch.sign(counts - model) * torch.sqrt(2.0 * deviance)

        return deviance

    sigma = torch.sqrt(torch.clamp(counts, min=1.0)) / sums
    data = counts / sums / sigma

    def weighted(values: torch.Tensor) -> torch.Tensor:
        return torch.clamp(expected(values), min=0.0) / sigma - data

    return weighted


def _fit_maps_batched(
    histograms: np.ndarray,
    t_ns: np.ndarray,
    irf: np.ndarray,
    period: float,
    initial_tau: SupportsFloat | None,
    initial_dT: SupportsFloat | None,
    initial_C: SupportsFloat | None,
    mode: str,
    fit_type: str,
    force_C_normalized: bool,
    p0: ArrayLike | None,
    bounds: Sequence[ArrayLike] | None,
    parameter_names: Sequence[str],
    amplitude_param: str,
    delay_param: str,
    lifetime_param: str,
    device: str | torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit the built-in model to every histogram as `fit_decay_to_irf` fits one.

    Return the parameters and their errors, one row per histogram, and
    whether each fit converged.
    """
    if mode not in {"model_shift", "irf_shift"}:
        raise ValueError(f"Unsupported mode: {mode}. Supported model_shift, irf_shift")
    fit_type = canonical_fit_type(fit_type)
    bins = len(t_ns)
    if bins < 2:
        raise ValueError("fit_lifetime_maps requires at least two time samples")
    step = float(t_ns[1] - t_ns[0])
    if not np.allclose(np.diff(t_ns), step):
        raise ValueError("fit_lifetime_maps requires uniformly spaced t values")

    target = select_device(device)
    pixels = len(histograms)
    counts = torch.from_numpy(histograms).to(target)
    irf_norm = irf / irf.sum()
    kernel = torch.from_numpy(irf_norm).to(target)[None]
    start = torch.from_numpy(t_ns - period - (period / 2.0) - 0.5 * step).to(target)

    seed_dT = initial_dT
    if p0 is not None and as_numpy(p0, dtype=float).size > 1:
        seed_dT = float(as_numpy(p0, dtype=float)[1])
    seeds = None
    if seed_dT is None:
        # each pixel starts from the shift between its peak and the IRF's
        seeds = _wrap_to_period(
            np.argmax(histograms, axis=1) - np.argmax(irf_norm), period=bins
        )
        kernel = _shift_cyclic(kernel, torch.from_numpy(seeds).to(target)[:, None])
        kernel = kernel / kernel.sum(dim=-1, keepdim=True)
        seed_dT = 0.0

    initial, names = resolve_fit_setup(
        None, p0, parameter_names, initial_C, seed_dT, initial_tau
    )
    lower, upper = _normalize_fit_bounds(
        bounds,
        len(initial),
        names,
        bins,
        1e-5,
        t_ns.max(),
        amplitude_param=amplitude_param,
        delay_param=delay_param,
        lifetime_param=lifetime_param,
    )
    initial, lower, upper, active = _fit_active_state(
        initial, (lower, upper), names, force_C_normalized, amplitude_param
    )
    free = torch.from_numpy(np.flatnonzero(active)).to(target)
    kernel = kernel.expand(pixels, -1)

    def fit(
        rows: torch.Tensor, fixed: torch.Tensor, columns: np.ndarray
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = torch.from_numpy(columns).to(target)

        def model(
            _: torch.Tensor, values: torch.Tensor, running: torch.Tensor
        ) -> torch.Tensor:
            return _decay_residuals(
                counts[rows[running]],
                kernel[rows[running]],
                start,
                step,
                period,
                mode,
                fit_type,
                fixed[running],
                indices,
            )(values)

        values, converged = fit_batched(
            model,
            start,
            torch.zeros_like(counts[rows]),
            fixed[:, indices],
            torch.from_numpy(lower[columns]),
            torch.from_numpy(upper[columns]),
            device=target,
        )
        return fixed.index_copy(-1, indices, values), converged

    def cost(rows: torch.Tensor, fixed: torch.Tensor) -> torch.Tensor:
        residual = _decay_residuals(
            counts[rows], kernel[rows], start, step, period, mode, fit_type, fixed, free
        )
        return (residual(fixed[:, free]) ** 2).sum(dim=-1)

    # shortcut: the corners of model_shift fall one bin apart only when the bins
    # of t fill the period, so check the corner of every bin if a shorter t
    # needs it
    phase = (start[0].item() * bins / period) % 1.0 if mode == "model_shift" else 0.0

    def settle(
        rows: torch.Tensor, full: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        full, converged = fit(rows, full, np.flatnonzero(active))
        corner = torch.round(full[:, 1] - phase) + phase
        resting = torch.nonzero((full[:, 1] - corner).abs() <= _CORNER_DISTANCE)[:, 0]
        pinned = full[resting]
        pinned[:, 1] = corner[resting]
        # steps across a corner fail, or shrink until the fit stops with the
        # other parameters unsettled, so dT stays on the corner while they are
        # fitted
        pinned, settled = fit(
            rows[resting], pinned, np.flatnonzero(active & (np.arange(3) != 1))
        )
        nudge = torch.zeros_like(pinned)
        nudge[:, 1] = _CORNER_NUDGE
        middle = cost(rows[resting], pinned)
        # a minimum on a corner is where the slope of the cost changes sign
        minimum = (
            settled
            & (cost(rows[resting], pinned - nudge) > middle)
            & (cost(rows[resting], pinned + nudge) > middle)
        )
        # a fit stalled on a corner that is no minimum may have its other
        # parameters unsettled, so SciPy fits it again
        stalled = (full[resting, 1] - corner[resting]).abs() <= _CORNER_STALL
        full[resting[minimum]] = pinned[minimum]
        converged[resting[minimum]] = True
        converged[resting[~minimum & stalled]] = False
        return full, converged

    def choose(
        full: torch.Tensor, converged: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        costs = cost(rows, full)
        best = (
            torch.where(torch.isnan(costs), torch.inf, costs).view(3, pixels).argmin(0)
        )
        chosen = best * pixels + torch.arange(pixels, device=target)
        return full[chosen], converged[chosen]

    # shifting the IRF by linear interpolation puts a corner in the cost at
    # every whole bin of dT, shifting the binned decay puts one wherever the
    # start of a bin crosses the start of the period, and each bin between two
    # corners can hold a minimum of its own, so each pixel also starts a bin to
    # either side
    rows = torch.arange(pixels, device=target).repeat(3)
    offsets = torch.tensor(
        [0.0, -1.0, 1.0], dtype=torch.float64, device=target
    ).repeat_interleave(pixels)
    full = torch.from_numpy(initial).to(target).repeat(3 * pixels, 1)
    full[:, 1] += offsets
    full, converged = choose(*settle(rows, full))

    # the first starts share the initial lifetime and can all end in the same
    # bin of dT, so the bins beside the chosen fit are tried from its values.
    # A minimum can lie a few hundredths of a bin past a corner, where a fit
    # arriving from a bin away steps back over the corner, so each start is
    # the mirror image of the chosen dT in the corner it crosses
    below = torch.ceil(full[:, 1] - phase) - 1 + phase
    above = torch.floor(full[:, 1] - phase) + 1 + phase
    beside = full.repeat(2, 1)
    beside[:, 1] = torch.cat([2 * below - full[:, 1], 2 * above - full[:, 1]])
    beside, settled = settle(rows[pixels:], beside)
    full, converged = choose(torch.cat([full, beside]), torch.cat([converged, settled]))

    residual = _decay_residuals(
        counts, kernel, start, step, period, mode, fit_type, full, free
    )
    parameters = full[:, free]
    slopes = full.clone()
    if mode == "model_shift":
        # exactly on a corner the derivative in dT comes out as zero, which is
        # the slope of neither side, so the errors use the slope just left of
        # it, the side a whole bin of irf_shift takes
        on_corner = full[:, 1] == torch.round(full[:, 1] - phase) + phase
        slopes[on_corner, 1] -= _CORNER_NUDGE
    slopes = slopes[:, free]
    basis = torch.eye(len(free), dtype=full.dtype, device=target)
    jacobian = torch.stack(
        [
            torch.func.jvp(residual, (slopes,), (direction.expand_as(slopes),))[1]
            for direction in basis
        ],
        dim=-1,
    )
    # CUDA takes seconds for the SVD of this many small matrices
    _, singular, right = torch.linalg.svd(jacobian.cpu(), full_matrices=False)
    singular, right = singular.to(target), right.to(target)
    kept = singular > torch.finfo(full.dtype).eps * bins * singular[:, :1]
    covariance = right.mT @ (torch.where(kept, singular**-2, 0.0)[..., None] * right)
    if fit_type != "likelihood" and bins > len(free):
        chi_square = (residual(parameters) ** 2).sum(dim=-1)
        covariance = covariance * (chi_square / (bins - len(free)))[:, None, None]
    variance = torch.diagonal(covariance, dim1=-2, dim2=-1)
    variance = torch.where(
        torch.isfinite(variance) & (variance >= 0), variance, torch.nan
    )

    values = full.cpu().numpy()
    errors = np.full(values.shape, np.nan)
    errors[:, active] = variance.sqrt().cpu().numpy()
    if fit_type == "curve_fit_circular" and delay_param in names:
        index = names.index(delay_param)
        if active[index] and np.isfinite(lower[index]) and np.isfinite(upper[index]):
            values[:, index] = _wrap_to_period(
                values[:, index],
                period=upper[index] - lower[index],
                center=0.5 * (lower[index] + upper[index]),
            )
    if seeds is not None:
        values[:, 1] = _wrap_to_period(seeds + values[:, 1], period=bins)
    return values, errors, converged.cpu().numpy()


def fit_lifetime_maps(
    data: ArrayLike,
    irf: ArrayLike,
    t: ArrayLike,
    period: SupportsFloat,
    initial_tau: SupportsFloat | None = None,
    initial_dT: SupportsFloat | None = None,
    initial_C: SupportsFloat | None = None,
    mode: str = "irf_shift",
    fit_type: str = "likelihood",
    force_C_normalized: bool | None = None,
    min_counts: SupportsFloat = 0.0,
    min_peak_counts: SupportsFloat = 0.0,
    min_nonzero_bins: SupportsInt = 1,
    valid_mask: ArrayLike | None = None,
    catch_exceptions: bool = True,
    model_fn: Callable[..., Any] | None = None,
    p0: ArrayLike | None = None,
    bounds: Sequence[ArrayLike] | None = None,
    parameter_names: Sequence[str] | None = None,
    param_names: Sequence[str] | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    amplitude_param: str = "C",
    delay_param: str = "dT",
    lifetime_param: str = "tau",
    device: str | torch.device = "auto",
) -> dict[str, Any]:
    """
    Fit every pixel histogram in a `(y, x, t)` image and return fit maps.

    Returns a dictionary with one map per fitted parameter and matching
    `*_err` maps. The default model keeps the historical `C`, `dT`,
    `tau`, `C_err`, `dT_err`, and `tau_err` maps. Custom models use
    `model_fn(t, irf, period, *params, **model_kwargs)` and return maps
    named by `parameter_names` or by the custom function signature. Invalid
    or failed pixels are filled with NaNs.

    `min_counts`, `min_peak_counts`, `min_nonzero_bins`, and
    `valid_mask` are applied before fitting so low-information pixels can
    be skipped cheaply.

    The built-in model is fitted to 8192 pixels at a time, or 65536 on a
    CUDA device, on `device`, as
    [`select_device`][brighteyes.common.select_device] reads it, through
    [`fit_batched`][brighteyes.common.fit_batched]. Each `fit_type`
    minimises the residuals that
    [`fit_decay_to_irf`][brighteyes.calibration.fit_decay_to_irf] minimises
    for one histogram. The cost has a corner every bin along `dT`: in
    `irf_shift` mode at every whole bin, because the IRF is shifted by linear
    interpolation, and in `model_shift` mode wherever the start of a bin of
    the shifted decay crosses the start of the period. Each pixel is
    therefore fitted from its starting `dT` and from one bin to either side
    of it, and keeps the fit of lowest cost. A fit that stops on a corner,
    where the slope of the cost along `dT` changes sign, keeps that `dT` and
    has its other parameters fitted with `dT` held there. A pixel whose
    batched fit does not converge or stops on a corner where the slope keeps
    its sign, and every pixel of a custom model, is fitted on its own with
    SciPy, as `fit_decay_to_irf` fits it.

    When `force_C_normalized` is left as `None`, the historical default
    is kept for the built-in single-exponential model (`C` fixed to 1)
    while custom models fit their amplitude parameter unless explicitly
    forced with `force_C_normalized=True`.

    Raises
    ------
    ValueError
        If the shapes of `data`, `irf`, `t` or `valid_mask` do not match,
        `t` or `irf` holds non-finite values, `irf` has a non-positive sum,
        or, for the built-in model, `mode` or `fit_type` is unknown or `t`
        has fewer than two samples or uneven spacing.
    """
    parameter_names = _resolve_parameter_names_alias(parameter_names, param_names)
    data_array = np.asarray(data, dtype=float)
    irf_hist = as_numpy(irf, dtype=float)
    t_ns = as_numpy(t, dtype=float)

    if data_array.ndim != 3:
        raise ValueError(
            f"data must have shape (ny, nx, nbins), got {data_array.shape}"
        )

    ny, nx, nbins = data_array.shape
    if irf_hist.shape != (nbins,):
        raise ValueError(f"irf must have shape ({nbins},), got {irf_hist.shape}")
    if t_ns.shape != (nbins,):
        raise ValueError(f"t must have shape ({nbins},), got {t_ns.shape}")
    if not np.all(np.isfinite(t_ns)):
        raise ValueError("t contains non-finite values")
    if not np.all(np.isfinite(irf_hist)) or np.sum(irf_hist) <= 0:
        raise ValueError("irf contains non-finite values or has non-positive sum")

    resolved_force_C_normalized = (
        model_fn is None if force_C_normalized is None else bool(force_C_normalized)
    )

    if model_fn is not None:
        p0_full, resolved_parameter_names = resolve_fit_setup(
            model_fn,
            p0,
            parameter_names,
            initial_C,
            initial_dT,
            initial_tau,
        )
    else:
        p0_full, resolved_parameter_names = resolve_fit_setup(
            None,
            p0,
            parameter_names,
            initial_C,
            initial_dT,
            initial_tau,
        )

    data_2d = data_array.reshape(-1, nbins)
    data_sums = np.sum(data_2d, axis=1)
    pixel_is_valid = (
        np.all(np.isfinite(data_2d), axis=1)
        & (data_sums > float(min_counts))
        & (np.max(data_2d, axis=1) >= float(min_peak_counts))
        & (np.count_nonzero(data_2d > 0, axis=1) >= int(min_nonzero_bins))
    )

    if valid_mask is not None:
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if valid_mask.shape == (ny, nx):
            valid_mask = valid_mask.ravel()
        elif valid_mask.shape != (ny * nx,):
            raise ValueError(
                f"valid_mask must have shape {(ny, nx)} or {(ny * nx,)}, got {valid_mask.shape}"
            )
        pixel_is_valid &= valid_mask

    valid_indices = np.flatnonzero(pixel_is_valid)

    fit_maps: dict[str, Any] = {
        "parameter_names": list(resolved_parameter_names),
        "param_names": list(resolved_parameter_names),
    }
    for name in resolved_parameter_names:
        fit_maps[name] = np.full((ny, nx), np.nan, dtype=float)
        fit_maps[f"{name}_err"] = np.full((ny, nx), np.nan, dtype=float)

    if valid_indices.size == 0:
        return fit_maps

    remaining = valid_indices
    if model_fn is None:
        converged = np.zeros(valid_indices.size, dtype=bool)
        pixels_per_block = (
            _PIXELS_PER_BLOCK_CUDA
            if select_device(device).type == "cuda"
            else _PIXELS_PER_BLOCK
        )
        for first in range(0, valid_indices.size, pixels_per_block):
            block = valid_indices[first : first + pixels_per_block]
            values, errors, settled = _fit_maps_batched(
                data_2d[block],
                t_ns,
                irf_hist,
                float(period),
                initial_tau,
                initial_dT,
                initial_C,
                mode,
                fit_type,
                resolved_force_C_normalized,
                p0,
                bounds,
                resolved_parameter_names,
                amplitude_param,
                delay_param,
                lifetime_param,
                device,
            )
            converged[first : first + block.size] = settled
            fitted = block[settled]
            for param_idx, name in enumerate(resolved_parameter_names):
                fit_maps[name].flat[fitted] = values[settled, param_idx]
                fit_maps[f"{name}_err"].flat[fitted] = errors[settled, param_idx]
        remaining = valid_indices[~converged]

    worker_kwargs: dict[str, Any] = {
        "nx": nx,
        "t": t_ns,
        "irf": irf_hist,
        "period": float(period),
        "initial_tau": initial_tau,
        "initial_dT": initial_dT,
        "initial_C": initial_C,
        "mode": mode,
        "fit_type": fit_type,
        "force_C_normalized": resolved_force_C_normalized,
        "model_fn": model_fn,
        "p0": p0_full if model_fn is not None else p0,
        "bounds": bounds,
        "parameter_names": resolved_parameter_names,
        "param_names": None,
        "model_kwargs": model_kwargs,
        "amplitude_param": amplitude_param,
        "delay_param": delay_param,
        "lifetime_param": lifetime_param,
        "catch_exceptions": catch_exceptions,
    }

    for idx in remaining:
        y, x, pixel_values, pixel_errors = _fit_map_one_pixel(
            int(idx), data_2d[int(idx)], **worker_kwargs
        )
        for param_idx, name in enumerate(resolved_parameter_names):
            fit_maps[name][y, x] = (
                pixel_values[param_idx] if param_idx < pixel_values.size else np.nan
            )
            fit_maps[f"{name}_err"][y, x] = (
                pixel_errors[param_idx] if param_idx < pixel_errors.size else np.nan
            )

    return fit_maps
