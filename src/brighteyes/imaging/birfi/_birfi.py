# Origin: VicidominiLab/birfi, src/birfi/birfi.py at 4ea6c4d.
"""Estimate instrument response functions from time-series data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import torch
from scipy.signal import savgol_filter
from torch.fft import fftn

from ...common import (
    decay_end_index,
    estimate_lifetime_from_centroid,
    partial_convolution,
    richardson_lucy,
    select_device,
    truncated_exponential,
)

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


class _FitParameters(TypedDict):
    """The exponential fitted to every channel: amplitudes, offsets and rate."""

    A: torch.Tensor
    C: torch.Tensor
    k: float


@dataclass(frozen=True, eq=False)
class BirfiResult:
    """What [`birfi`][brighteyes.imaging.birfi.birfi] estimated from the decays.

    Every tensor holds the channels on its last axis.

    Attributes
    ----------
    time
        The time of each sample.
    data
        The decays, as float32.
    t0
        The index where the decay of each channel starts.
    t1
        The index where the decay of each channel ends.
    parameters
        The amplitude `A` and the offset `C` of each channel, and the decay
        rate `k` they share.
    fit
        The fitted exponential of each channel.
    kernel
        The fitted exponential, normalised to a sum of 1, that the decays are
        deconvolved by.
    irf
        The instrument response of each channel.
    forward_model
        The instrument response convolved with the kernel, plus the offset,
        which models the measured decays.
    """

    time: torch.Tensor
    data: torch.Tensor
    t0: torch.Tensor
    t1: torch.Tensor
    parameters: _FitParameters
    fit: torch.Tensor
    kernel: torch.Tensor
    irf: torch.Tensor
    forward_model: torch.Tensor


# TODO: rename to estimate_irf
def birfi(
    data: torch.Tensor | ArrayLike,
    dt: float,
    device: str | torch.device = "auto",
    lr: float = 1e-2,
    steps: int = 1000,
    rl_iterations: int = 30,
    regularization: int = 3,
    window_length: int = 11,
    polyorder: int = 3,
    persistence: int = 5,
    threshold: float = 0.05,
) -> BirfiResult:
    """Estimate the instrument response of each channel of a set of decays.

    `data` holds one decay, or one decay per channel on its last axis, sampled
    every `dt`. BIRFI finds where each decay starts and ends, fits one
    exponential decay rate to all channels by gradient descent, and
    deconvolves every channel by that exponential with Richardson-Lucy
    iterations.

    Parameters
    ----------
    device
        Where the estimation runs, as
        [`select_device`][brighteyes.common.select_device] reads it.
    lr, steps
        The learning rate and the number of steps of the exponential fit.
    rl_iterations, regularization
        The number of Richardson-Lucy iterations, and the width of the median
        filter applied after each, 1 for none.
    window_length, polyorder
        The Savitzky-Golay filter that smooths the derivative of each decay.
    persistence, threshold
        A decay ends where its smoothed slope stays above `threshold`, as a
        fraction of the channel's range, for `persistence` samples.

    Raises
    ------
    ValueError
        If `data` has more than two axes, or `window_length` is even.
    """
    data, time = _prepare(data, dt, device)
    t0, t1 = _find_decay_bounds(
        data, dt, window_length, polyorder, persistence, threshold
    )
    parameters = _fit_exponential(data, time, dt, t0, t1, lr=lr, steps=steps)
    fit = _generate_fit(data, time, dt, t0, parameters)
    kernel = _generate_kernel(time, parameters)
    irf = _deconvolve(
        data,
        kernel,
        parameters,
        iterations=rl_iterations,
        regularization=regularization,
    )
    return BirfiResult(
        time,
        data,
        t0,
        t1,
        parameters,
        fit,
        kernel,
        irf,
        _forward_model(irf, kernel, parameters),
    )


def _prepare(
    data: torch.Tensor | ArrayLike, dt: float, device: str | torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the decays as a float32 (time, channel) tensor on the device, and the time.

    Raises
    ------
    ValueError
        If `data` has more than two axes.
    """
    target = select_device(device)
    tensor = torch.as_tensor(data, dtype=torch.float32)
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(1).clone().to(target)
    elif tensor.dim() == 2:
        tensor = tensor.clone().to(target)
    elif tensor.dim() > 2:
        raise ValueError("data must be 1D or 2D tensor")
    time = torch.arange(tensor.shape[0], device=target) * dt
    return tensor, time


def _find_decay_bounds(
    data: torch.Tensor,
    dt: float,
    window_length: int = 11,
    polyorder: int = 3,
    persistence: int = 5,
    threshold: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the indices where the decay of each channel starts and ends.

    Raises
    ------
    ValueError
        If `window_length` is even.
    """
    if window_length % 2 == 0:
        raise ValueError("window_length must be odd.")

    t0s, t1s = [], []
    y_range = data.max(dim=0).values - data.min(dim=0).values

    # TODO: EMBARASSINGLY PARALLEL PROBLEM
    # TODO: what is savgol_filter (theory)
    for c in range(data.shape[1]):
        # Move data to CPU for scipy (savgol_filter), then back to device
        y = data[:, c].detach().cpu().numpy()
        dy = savgol_filter(
            y,
            window_length=window_length,
            polyorder=polyorder,
            deriv=1,
            delta=dt,
        )
        dy = torch.tensor(dy, dtype=data.dtype, device=data.device)

        # t0: global minimum of derivative
        t0 = int(torch.argmin(dy))

        # t1: first point after t0 with persistent positive derivative
        t1 = decay_end_index(
            data[:, c], dy, t0, persistence, threshold, y_range[c].item()
        )

        t0s.append(t0)
        t1s.append(t1)

    return torch.tensor(t0s, device=data.device), torch.tensor(t1s, device=data.device)


def _fit_exponential(
    data: torch.Tensor,
    time: torch.Tensor,
    dt: float,
    t0: torch.Tensor,
    t1: torch.Tensor,
    offset: int = 0,
    lr: float = 1e-2,
    steps: int = 1000,
) -> _FitParameters:
    """Fit one exponential decay rate, with an amplitude and offset per channel."""
    device, dtype = data.device, data.dtype
    num_channels = data.shape[1]
    A = (
        (data.max(dim=0).values - data.min(dim=0).values)
        .clone()
        .detach()
        .to(device)
        .requires_grad_(True)
    )
    Cparam = data.min(dim=0).values.clone().detach().to(device).requires_grad_(True)

    cc = num_channels // 2  # central channel index
    tau = estimate_lifetime_from_centroid(time, data[..., cc], t0[cc], t1[cc])
    k = (1.0 / tau).clone().detach().to(device).requires_grad_(True)

    opt = torch.optim.Adam([A, Cparam, k], lr=lr)

    for _ in range(steps):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device, dtype=dtype)
        # TODO: parallelize over channels
        for c in range(num_channels):
            y = data[t0[c] + offset : t1[c] + 1, c]
            x = torch.arange(len(y), device=device, dtype=dtype) * dt
            y_pred = A[c] * torch.exp(-k * x) + Cparam[c]
            loss = loss + torch.mean((y - y_pred) ** 2)
        loss = loss / num_channels
        torch.autograd.backward(loss)
        opt.step()

    return {"A": A.detach(), "C": Cparam.detach(), "k": k.detach().item()}


def _generate_fit(
    data: torch.Tensor,
    time: torch.Tensor,
    dt: float,
    t0: torch.Tensor,
    parameters: _FitParameters,
) -> torch.Tensor:
    """Return the fitted exponential of each channel."""
    exp_curves = torch.zeros_like(data, device=data.device)

    for c in range(data.shape[1]):
        params: dict[str, float | torch.Tensor] = {
            "A": parameters["A"][c],
            "C": parameters["C"][c],
            "k": parameters["k"],
            "t0": int(t0[c]) * dt,
        }
        exp_curves[:, c] = truncated_exponential(time, params).to(data.device)

    return exp_curves


def _generate_kernel(time: torch.Tensor, parameters: _FitParameters) -> torch.Tensor:
    """Return the fitted exponential from time 0, normalised to a sum of 1."""
    params = {
        "A": 1,
        "C": 0,
        "k": parameters["k"],
        "t0": 0,
    }

    exp_curve = truncated_exponential(time, params).to(time.device)
    exp_curve = torch.clamp(exp_curve, min=0)  # enforce positivity
    exp_curve /= exp_curve.sum()  # normalize kernel
    return exp_curve

# TODO: remove this,
# use richardson_lucy and adapt it
def _deconvolve(
    data: torch.Tensor,
    kernel: torch.Tensor,
    parameters: _FitParameters,
    iterations: int = 30,
    eps: float = 1e-4,
    regularization: int = 3,
) -> torch.Tensor:
    """Deconvolve each channel, less its offset, by the kernel."""
    device = data.device
    kernel_t = kernel.clone().flip(0).to(device)  # time-reversed kernel
    kernel_fft = fftn(kernel.clone().to(device), dim=0)
    kernel_t_fft = fftn(kernel_t, dim=0)

    # Subtract offset
    y = data.detach().clone().to(dtype=torch.float32, device=device) - parameters[
        "C"
    ].unsqueeze(0).to(device)
    y = torch.clamp(y, min=0)

    return richardson_lucy(
        y, kernel_fft, kernel_t_fft, iterations, eps, regularization, labels=("xc", "x")
    )


def _forward_model(
    irf: torch.Tensor, kernel: torch.Tensor, parameters: _FitParameters
) -> torch.Tensor:
    """Return the responses convolved with the kernel, plus each channel's offset."""
    forward = partial_convolution(
        irf, kernel, dim1="xc", dim2="x", axis="x", fourier=(False, False)
    )
    forward += parameters["C"].unsqueeze(0).to(forward.device)
    return forward
