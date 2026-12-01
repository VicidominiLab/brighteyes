# Origin: VicidominiLab/birfi, src/birfi/utils.py at 4ea6c4d.
# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/tools_phasor.py at 821248e.
# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/graph.py at 821248e.
# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/alignment.py at 821248e.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/graph_tools.py at 85f0d96.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/tools_phasor.py at 85f0d96.
"""Fluorescence decay models, lifetime estimators and phasors."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, SupportsFloat, cast

import numpy as np
import torch
from numpy.typing import NDArray
from scipy import ndimage
from scipy.signal import savgol_filter

from ._arrays import as_numpy

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike

Array = NDArray[Any]
FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
FitParameters = Mapping[str, float | torch.Tensor]


def truncated_exponential(
    t: torch.Tensor | np.ndarray[Any, Any] | Sequence[float], params: FitParameters
) -> torch.Tensor:
    """Generate a truncated exponential curve."""
    A, k, C, t0 = params["A"], params["k"], params["C"], params["t0"]

    t = torch.as_tensor(t)

    y = torch.where(t >= t0, A * torch.exp(-(t - t0) * k) + C, torch.ones_like(t) * C)

    return y


def estimate_lifetime_from_centroid(
    x: torch.Tensor, y: torch.Tensor, t0: int | torch.Tensor, t1: int | torch.Tensor
) -> torch.Tensor:
    """Estimate lifetime from the signal centroid."""
    x = torch.as_tensor(x[t0 : t1 + 1], dtype=torch.float32)
    x = x - x.min()  # shift to start at 0

    # Baseline subtraction and clamping
    y = torch.as_tensor(y[t0 : t1 + 1], dtype=torch.float32)
    y_clamped = torch.clamp(y - y.min(), min=0.0)  # subtract baseline and clamp to zero

    # Centroid-based lifetime estimation
    tau = torch.sum(x * y_clamped) / torch.sum(y_clamped)

    return tau


def decay_end_index(
    y: NDArray[np.floating[Any]] | torch.Tensor,
    dy: NDArray[np.floating[Any]] | torch.Tensor,
    start: int,
    persistence: int,
    threshold: float,
    value_range: float,
) -> int:
    """Return the index where a decay that falls from `start` ends.

    The end is the first index after `start` whose next `persistence` values
    of the slope `dy` average above zero while `y`, `persistence` samples
    later, lies more than `threshold * value_range` above its minimum. When no
    index qualifies, the end is the last index of `dy`. The comparison runs in
    the array type and dtype of `y` and `dy`, NumPy or torch.
    """
    for i in range(start + 1, len(dy) - persistence):
        amplitude = max(float(y[i + persistence] - y.min()), 0.0)
        if dy[i : i + persistence].mean() > 0 and amplitude > threshold * value_range:
            return i
    return len(dy) - 1


def estimate_lifetime_from_decay_window(
    x: ArrayLike,
    y: ArrayLike,
    window_length: int = 11,
    polyorder: int = 3,
    persistence: int = 5,
    threshold: float = 0.05,
    axis: int = 0,
    return_bounds: bool = False,
) -> Any:
    """Estimate fluorescence lifetime from the centroid of a detected decay window."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    if x.ndim != 1:
        raise ValueError("x must be a 1D time axis")
    if y.ndim == 0:
        raise ValueError("y must contain at least one sample")
    if y.shape[axis] != x.shape[0]:
        raise ValueError("x and y must have matching lengths along the time axis")

    y_moved = np.moveaxis(y, axis, 0)
    original_shape = y_moved.shape[1:]
    y_2d = y_moved.reshape(x.shape[0], -1)
    n_time = y_2d.shape[0]

    if n_time < 3:
        raise ValueError("at least three time samples are required")
    if persistence < 1:
        raise ValueError("persistence must be at least 1")
    if window_length % 2 == 0:
        raise ValueError("window_length must be odd")
    if window_length > n_time:
        raise ValueError("window_length cannot exceed the number of time samples")
    if polyorder >= window_length:
        raise ValueError("polyorder must be smaller than window_length")

    delta = float(np.mean(np.diff(x))) if n_time > 1 else 1.0
    dy = savgol_filter(
        y_2d,
        window_length=window_length,
        polyorder=polyorder,
        deriv=1,
        delta=delta,
        axis=0,
        mode="interp",
    )

    t0: Any = np.argmin(dy, axis=0)
    y_range = np.max(y_2d, axis=0) - np.min(y_2d, axis=0)
    t1: Any = np.full(y_2d.shape[1], n_time - 1, dtype=int)
    tau: Any = np.full(y_2d.shape[1], np.nan, dtype=float)

    for ch in range(y_2d.shape[1]):
        t1[ch] = decay_end_index(
            y_2d[:, ch], dy[:, ch], int(t0[ch]), persistence, threshold, y_range[ch]
        )

        x_window = x[t0[ch] : t1[ch] + 1]
        y_window = y_2d[t0[ch] : t1[ch] + 1, ch]
        x_local = x_window - np.min(x_window)
        y_clamped = np.clip(y_window - np.min(y_window), a_min=0.0, a_max=None)
        weight_sum = np.sum(y_clamped)
        if weight_sum > 0.0:
            tau[ch] = np.sum(x_local * y_clamped) / weight_sum

    tau = tau.reshape(original_shape) if original_shape else tau[0]
    t0 = t0.reshape(original_shape) if original_shape else int(t0[0])
    t1 = t1.reshape(original_shape) if original_shape else int(t1[0])

    if return_bounds:
        return tau, t0, t1
    return tau


def estimate_lifetime_from_log_fit(
    data_hist: ArrayLike,
    t_ns: ArrayLike,
    dt_ns: float,
    nbin: int,
    period_ns: float,
    start_level: float = 0.95,
    end_level: float = 0.25,
) -> tuple[Any, Any, Any, Any, Any]:
    """Estimate lifetime by fitting a log-linear decay section."""
    data_hist = np.asarray(data_hist, dtype=float)
    t_ns = np.asarray(t_ns, dtype=float)
    if (
        data_hist.size < 4
        or t_ns.size != data_hist.size
        or not np.isfinite(dt_ns)
        or dt_ns <= 0
        or nbin <= 0
        or not np.isfinite(period_ns)
        or period_ns <= 0
        or not np.isfinite(start_level)
        or not np.isfinite(end_level)
        or not (0.0 < end_level < start_level < 1.0)
    ):
        return None, None, None, None, None

    peak_idx = int(np.argmax(data_hist))
    trace_sum_peak0 = np.roll(data_hist, -peak_idx)
    trace_x_peak0_ns = np.roll(
        np.mod(t_ns - t_ns[peak_idx], period_ns),
        -peak_idx,
    )

    peak_value = float(trace_sum_peak0[0])
    if not np.isfinite(peak_value) or peak_value <= 0:
        return None, None, peak_idx, trace_sum_peak0, trace_x_peak0_ns

    y_start = start_level * peak_value
    idx_start_candidates = np.flatnonzero(trace_sum_peak0 <= y_start)
    fallback_levels = [end_level, 0.30, 0.40]
    fallback_levels = [level for level in fallback_levels if 0.0 < level < start_level]
    fallback_levels = list(dict.fromkeys(fallback_levels))
    idx_end_candidates = np.asarray([], dtype=int)
    selected_end_level = None
    for candidate_end_level in fallback_levels:
        y_end_candidate = candidate_end_level * peak_value
        idx_end_candidate = np.flatnonzero(trace_sum_peak0 <= y_end_candidate)
        if idx_start_candidates.size != 0 and idx_end_candidate.size != 0:
            selected_end_level = candidate_end_level
            idx_end_candidates = idx_end_candidate
            break

    if (
        selected_end_level is None
        or idx_start_candidates.size == 0
        or idx_end_candidates.size == 0
    ):
        return None, None, peak_idx, trace_sum_peak0, trace_x_peak0_ns

    start_idx = int(idx_start_candidates[0])
    end_idx = int(idx_end_candidates[0])
    if end_idx <= start_idx:
        return None, None, peak_idx, trace_sum_peak0, trace_x_peak0_ns

    y_section = trace_sum_peak0[start_idx : end_idx + 1]
    x_section_ns = trace_x_peak0_ns[start_idx : end_idx + 1]
    positive = y_section > 0
    if np.count_nonzero(positive) < 4:
        return None, None, peak_idx, trace_sum_peak0, trace_x_peak0_ns

    x_fit_bins = np.arange(start_idx, end_idx + 1, dtype=float)[positive]
    x_fit_ns = x_section_ns[positive]
    y_fit_input = y_section[positive]
    slope, intercept = np.polyfit(x_fit_bins, np.log(y_fit_input), 1)
    if not np.isfinite(slope) or slope >= 0:
        return None, None, peak_idx, trace_sum_peak0, trace_x_peak0_ns

    tau_ns = -float(dt_ns) / slope
    if not np.isfinite(tau_ns) or tau_ns <= 0:
        return None, None, peak_idx, trace_sum_peak0, trace_x_peak0_ns

    y_fit = np.exp(intercept + slope * x_fit_bins)
    x_fit_bins_plot = np.mod(x_fit_bins + int(peak_idx), int(nbin))
    x_fit_ns_plot = np.mod(x_fit_ns + int(peak_idx) * dt_ns, period_ns)

    fit_curve = {
        "fit_len": int(end_idx - start_idx + 1),
        "x_fit_bins": x_fit_bins_plot,
        "x_fit_ns": x_fit_ns_plot,
        "y_fit": y_fit,
    }
    return float(tau_ns), fit_curve, peak_idx, trace_sum_peak0, trace_x_peak0_ns


def estimate_lifetime_from_circular_mean(
    counts: ArrayLike,
    t0_ns: float,
    repetition_rate_MHz: float = 40.0,
    background_per_bin: float = 0.0,
    truncate_ns: float | None = None,
) -> float:
    """Estimate lifetime from the circular mean delay after `t0_ns`."""
    y = np.asarray(counts, dtype=float)
    n = y.size

    Tcycle_ns = 1e3 / repetition_rate_MHz
    dt_ns = Tcycle_ns / n
    t_ns = (np.arange(n) + 0.5) * dt_ns
    delay_ns = (t_ns - t0_ns) % Tcycle_ns
    w = np.clip(y - background_per_bin, 0.0, None)

    if truncate_ns is not None:
        keep = delay_ns < truncate_ns
        w = w[keep]
        delay_ns = delay_ns[keep]

    s0 = np.sum(w)
    if s0 <= 0:
        return np.nan

    # numpy types the ratio of two sums as Any
    return cast("float", np.sum(w * delay_ns) / s0)


def weighted_lifetime_statistics(
    lifetime: ArrayLike, weights: ArrayLike | None = None
) -> tuple[float, float]:
    """Return weighted mean and RMS for finite lifetime values."""
    lifetime = np.asarray(lifetime, dtype=float).ravel()
    mask = np.isfinite(lifetime)
    if weights is None:
        values = lifetime[mask]
        if values.size == 0:
            return np.nan, np.nan
        return float(np.mean(values)), float(np.std(values))

    weight_values = np.asarray(weights, dtype=float).ravel()
    if weight_values.size != lifetime.size:
        raise ValueError("weights must match lifetime size")
    mask &= np.isfinite(weight_values) & (weight_values > 0)
    values = lifetime[mask]
    weight_values = weight_values[mask]
    if values.size == 0 or np.sum(weight_values) <= 0:
        return np.nan, np.nan
    mean = float(np.average(values, weights=weight_values))
    variance = float(np.average((values - mean) ** 2, weights=weight_values))
    return mean, float(np.sqrt(max(variance, 0.0)))


def threshold_lifetime_map(
    lifetime: ArrayLike,
    intensity: ArrayLike | None = None,
    threshold: float = 0.05,
    finite_only: bool = True,
) -> tuple[FloatArray, FloatArray | None, NDArray[np.bool_]]:
    """Return thresholded lifetime and intensity values with their mask."""
    lifetime = np.asarray(lifetime, dtype=float)
    if intensity is None:
        mask = np.ones(lifetime.shape, dtype=bool)
        intensity_values = None
    else:
        intensity = np.asarray(intensity, dtype=float)
        if intensity.shape != lifetime.shape:
            raise ValueError("intensity and lifetime must have the same shape")
        max_counts = np.nanmax(intensity)
        if not np.isfinite(max_counts) or max_counts <= 0:
            mask = np.zeros(lifetime.shape, dtype=bool)
        else:
            mask = intensity > float(threshold) * max_counts
        intensity_values = intensity[mask].ravel()

    if finite_only:
        mask &= np.isfinite(lifetime)
        if intensity is not None:
            mask &= np.isfinite(intensity)
            intensity_values = intensity[mask].ravel()

    return lifetime[mask].ravel(), intensity_values, mask


def correct_phasor(
    phasor_data: ComplexArray | complex | None,
    laser_phasor: complex,
    coeff: complex = 1.0,
    laser_correction: bool = True,
) -> ComplexArray | complex:
    """Apply laser and scale corrections to phasor values."""
    if phasor_data is None:
        raise (ValueError("call before calculate_phasor_on_img_ch(...)"))

    if laser_correction:
        return cast(
            "ComplexArray | complex",
            phasor_data * coeff * np.exp(1j * (-np.angle(laser_phasor))),
        )
    else:
        return phasor_data * coeff


def centered_periodic_exponential(
    t: ArrayLike, C: float, tau: float, period: float
) -> FloatArray:
    """Evaluate a periodic single-exponential decay."""
    t = np.asarray(t, dtype=float)
    offset = (t.max() - t.min()) / 2
    return cast(
        "FloatArray",
        C
        * (np.heaviside(t - offset, 1) + 1 / (np.exp(period / tau) - 1))
        * np.exp((-t + offset) / tau),
    )


def phasor_to_polar(g0: Any, s0: Any) -> tuple[Any, Any]:
    """Convert Cartesian phasor coordinates into modulus and phase."""
    phi = np.arctan2(s0, g0)
    m = np.sqrt(s0**2 + g0**2)
    return m, phi


def polar_to_phasor(m: Any, phi: Any) -> tuple[Any, Any]:
    """Convert modulus and phase into Cartesian phasor coordinates."""
    g0 = np.cos(phi) * m
    s0 = np.sin(phi) * m
    return g0, s0


def phasor(
    data: Array, threshold: float = 0, harmonic: int = 1, time_axis: int = -1
) -> ComplexArray:
    """Calculate the phasor of each decay histogram in `data`.

    The phasor is the complex conjugate of the `harmonic` term of the Fourier
    transform along `time_axis`, divided by the histogram's total count. The
    result has the shape of `data` without `time_axis`, so one histogram gives
    a 0-d array. A histogram whose count is below `threshold`, or is zero,
    gives NaN.
    """
    flux = data.sum(time_axis)
    transform = np.take(
        np.fft.fft(data, axis=time_axis), harmonic, axis=time_axis
    ).conj()
    # a histogram of zero counts divides 0 by 0, which gives the NaN wanted
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux < threshold, np.nan + 1j * np.nan, transform / flux)


def _polar(g0_or_complex: Array, s0: Array | None) -> tuple[Any, Any]:
    """Return the modulus and phase of complex phasors, or of their two parts."""
    if s0 is None:
        return np.abs(g0_or_complex), np.angle(g0_or_complex)
    g0 = g0_or_complex
    return np.sqrt(s0**2 + g0**2), np.arctan2(s0, g0)


def tau_phi(
    g0_or_complex: Array, s0: Array | None = None, dfd_freq: float = 41.48e6
) -> Any:
    """Calculate lifetime from phasor phase."""
    _, phi = _polar(g0_or_complex, s0)

    tau_phi = np.tan(phi) / (2 * np.pi * dfd_freq)

    return tau_phi


def tau_m(
    g0_or_complex: Array, s0: Array | None = None, dfd_freq: float = 41.48e6
) -> Any:
    """Calculate lifetime from phasor modulation."""
    m, _ = _polar(g0_or_complex, s0)

    tau_m = np.sqrt((1.0 / (m**2)) - 1) / (2 * np.pi * dfd_freq)

    return tau_m


def phasor_lifetimes(
    g0_or_complex: Array, s0: Array | None = None, dfd_freq: float = 41.48e6
) -> tuple[Any, Any, Any, Any]:
    """Calculate phasor magnitude, phase, and both lifetime estimates."""
    m, phi = _polar(g0_or_complex, s0)

    tau_phi = np.tan(phi) / (2 * np.pi * dfd_freq)
    tau_m = np.sqrt((1.0 / (m**2)) - 1) / (2 * np.pi * dfd_freq)

    return phi, m, tau_phi, tau_m


def phasor_map(data_input: Array, threshold: float = 1, harmonic: int = 1) -> Any:
    """Calculate phasors for each pixel in an image stack."""
    data_input_shape = data_input.shape
    if len(data_input_shape) <= 3:
        raise ValueError("data_input must have 3 or more dimensions")
    elif len(data_input_shape) >= 6:
        raise ValueError("use calculate_phasor_on_img_ch() instead")

    if len(data_input_shape) == 3:
        data_input = data_input[None, None, :, :, :]
    elif len(data_input_shape) == 4:
        data_input = data_input[None, :, :, :, :]

    out = np.zeros(data_input.shape)

    for rr in np.arange(data_input.shape[-5]):
        for zz in np.arange(data_input.shape[-4]):
            for yy in np.arange(data_input.shape[-3]):
                for xx in np.arange(data_input.shape[-2]):
                    out[rr, zz, yy, xx] = phasor(
                        data_input[rr, zz, yy, xx, :], threshold, harmonic
                    )

    if len(data_input_shape) == 3:
        out = out[0, 0, :, :, :]
    elif len(data_input_shape) == 4:
        out = out[0, :, :, :, :]

    return out


def phasor_correction(laser: Array, laser_irf: Array) -> Any:
    """Calculate the phasor correction between laser histograms."""
    phasor_laser = phasor(laser)
    phasor_laser_irf = phasor(laser_irf)

    angle_laser = np.angle(phasor_laser)
    angle_laser_irf = np.angle(phasor_laser_irf)

    return np.exp(-1j * (angle_laser - angle_laser_irf))


def threshold_intensity(intensity_map: Array, threshold: float = 0.15) -> Array:
    """Return intensity values above a fraction of the maximum."""
    max_counts = intensity_map.max()
    idx = intensity_map > threshold * max_counts
    thresholded_intensity = intensity_map[idx]
    return cast("Array", thresholded_intensity)


def threshold_phasor(
    intensity_map: Array, phasor_map: Array, threshold: float = 0.15
) -> Array:
    """Return phasor values whose intensity exceeds a relative threshold."""
    max_counts = intensity_map.max()
    idx = intensity_map > threshold * max_counts
    thresholded_phasor = phasor_map[idx].ravel()

    return cast("Array", thresholded_phasor)


def median_filter_phasors(phasor_map: Array, window: int = 3) -> Array:
    """Apply a median filter to a phasor map."""
    filtered_phasors = ndimage.median_filter(phasor_map, size=window)

    return cast("Array", filtered_phasors)


def irf_phase_correction(hist_irf: ArrayLike, n_bins: int) -> Any:
    """Return the phase of an IRF histogram's phasor in histogram bins.

    A 2D `hist_irf` is a (time, channel) stack, and any other shape has time
    on its last axis. The phasor is computed in float64.
    """
    histograms = as_numpy(hist_irf, dtype=float)
    phasors_irf = phasor(
        histograms, threshold=1, time_axis=0 if histograms.ndim == 2 else -1
    )
    angle_irf = np.angle(phasors_irf)
    correction_term = (angle_irf / (2 * np.pi)) * n_bins

    return correction_term


def polar_to_complex(m: Any, phi: Any) -> Any:
    """Convert phasor magnitude and phase to a complex value."""
    return m * np.exp(-1j * phi)


def periodic_exponential_decay(
    t: np.ndarray,
    C: float,
    tau: float,
    period: float,
    shift_bins: float = 0.0,
    mode: str = "binned",
) -> np.ndarray:
    """Return a mono-exponential decay that repeats every `period`, centred on `t`.

    Parameters
    ----------
    t
        Time axis in nanoseconds.
    C
        Amplitude of the model.
    tau
        Lifetime in nanoseconds.
    period
        Repetition period in nanoseconds.
    shift_bins
        Shift of the decay in histogram bins.
    mode
        `"sampled"` evaluates the decay at each time, and `"binned"`
        integrates it over each bin of a uniformly spaced `t`.
    """
    t_ns = as_numpy(t, dtype=float)
    C_norm = float(C)
    tau_ns = float(tau)
    period_ns = float(period)
    mode = str(mode).lower()
    shift_ns = float(shift_bins * (period_ns / len(t_ns)))

    # Center the decay on the middle bin before applying the sub-bin shift.
    t_local_ns = t_ns - shift_ns - period_ns - (period_ns / 2)

    match mode:
        case "binned":
            if len(t_ns) < 2:
                raise ValueError("mode='binned' requires at least two time samples")

            dt_ns = float(t_ns[1] - t_ns[0])
            if not np.allclose(np.diff(t_ns), dt_ns):
                raise ValueError("mode='binned' requires uniformly spaced t values")

            t_start_ns = t_local_ns - 0.5 * dt_ns
            u0_ns = np.mod(t_start_ns, period_ns)
            u1_ns = u0_ns + dt_ns
            denom = 1 - np.exp(-period_ns / tau_ns)

            model_hist = np.empty_like(t_ns, dtype=float)
            same_period = u1_ns <= period_ns

            model_hist[same_period] = (
                tau_ns
                * (
                    np.exp(-u0_ns[same_period] / tau_ns)
                    - np.exp(-u1_ns[same_period] / tau_ns)
                )
                / denom
            )

            if np.any(~same_period):
                wrapped_u1_ns = u1_ns[~same_period] - period_ns
                first_leg = (
                    tau_ns
                    * (
                        np.exp(-u0_ns[~same_period] / tau_ns)
                        - np.exp(-period_ns / tau_ns)
                    )
                    / denom
                )
                second_leg = tau_ns * (1.0 - np.exp(-wrapped_u1_ns / tau_ns)) / denom
                model_hist[~same_period] = first_leg + second_leg
        case "sampled":
            model_hist = np.exp(-(np.mod(t_local_ns, period_ns)) / tau_ns) / (
                1 - np.exp(-period_ns / tau_ns)
            )
        case _:
            raise ValueError(
                f"Unsupported periodic_exponential_decay mode: {mode}. Supported sampled, binned"
            )

    model_hist = C_norm * model_hist / model_hist.sum()

    # numpy types the ratio of an array and its sum as Any
    return cast("np.ndarray", model_hist)


def rectangular_irf(t: ArrayLike, dt: SupportsFloat) -> np.ndarray:
    """Return a rectangular IRF of half-width `dt` around `(max(t) - min(t)) / 2`."""
    t_ns = as_numpy(t, dtype=float)
    dt_ns = float(dt)
    offset_ns = (t_ns.max() - t_ns.min()) / 2
    return np.where((t_ns >= offset_ns - dt_ns) & (t_ns <= offset_ns + dt_ns), 1.0, 0.0)


def lifetime_maps_to_stack(
    fit_maps: Mapping[str, Any], names: Sequence[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    """Return a stack and name list from a fit-map dictionary."""
    if names is None:
        if "parameter_names" in fit_maps:
            parameter_names = list(fit_maps["parameter_names"])
            names = parameter_names + [
                f"{name}_err" for name in parameter_names if f"{name}_err" in fit_maps
            ]
        elif "param_names" in fit_maps:
            param_names = list(fit_maps["param_names"])
            names = param_names + [
                f"{name}_err" for name in param_names if f"{name}_err" in fit_maps
            ]
        else:
            names = ("C", "dT", "tau", "C_err", "dT_err", "tau_err")
    names = list(names)
    return np.stack(
        [np.asarray(fit_maps[name], dtype=float) for name in names], axis=0
    ), names


def phasor_delay(
    hist: ArrayLike, period_ns: float, harmonic: int = 1
) -> tuple[Any, Any, Any]:
    """Return a histogram's phasor, its phase and the delay in ns."""
    hist = as_numpy(hist, dtype=float)
    phasor_value = phasor(hist, harmonic=harmonic)
    phase_rad = np.mod(np.angle(phasor_value), 2 * np.pi)
    delay_ns = phase_rad / (2 * np.pi) * period_ns
    return phasor_value, phase_rad, delay_ns
