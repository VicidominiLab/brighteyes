# Origin: VicidominiLab/birfi, src/birfi/birfi.py at 4ea6c4d.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/tools_phasor.py at 85f0d96.
# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/alignment.py at 821248e.
"""Richardson-Lucy deconvolution along the time axis."""

from __future__ import annotations

from typing import Final

import torch

from ._arrays import median_filter
from ._convolution import partial_convolution

DEFAULT_IRF_ITERATIONS: Final = 300


def richardson_lucy(
    data: torch.Tensor,
    kernel_fft: torch.Tensor,
    kernel_flipped_fft: torch.Tensor,
    iterations: int,
    eps: float,
    regularization: int,
    labels: tuple[str, str] = ("t", "t"),
) -> torch.Tensor:
    """Deconvolve `data` by a kernel along its time axis with Richardson-Lucy steps.

    The estimate starts from ones in the dtype and on the device of `data`, so
    the computation runs in that dtype. Each step convolves the estimate with
    the kernel, divides `data` by the result clamped below at `eps`,
    convolves that ratio with the flipped kernel, multiplies it into the
    estimate and clamps the estimate at zero.

    Parameters
    ----------
    kernel_fft, kernel_flipped_fft
        Fourier transforms along time of the kernel and of the kernel reversed
        in time.
    regularization
        Window of a temporal median filter applied to the estimate after each
        step, with replicated edges; 1 or less leaves the estimate unfiltered.
    labels
        Axis labels of `data` and of the kernels, as
        [`partial_convolution`][brighteyes.common.partial_convolution] reads
        them. The first label of `data` names the time axis.
    """
    data_labels, kernel_labels = labels
    axis = data_labels[0]
    estimate = torch.ones_like(data)
    for _ in range(iterations):
        conv = partial_convolution(
            estimate,
            kernel_fft,
            dim1=data_labels,
            dim2=kernel_labels,
            axis=axis,
            fourier=(False, True),
        )
        conv = torch.clamp(conv, min=eps)
        correction = partial_convolution(
            data / conv,
            kernel_flipped_fft,
            dim1=data_labels,
            dim2=kernel_labels,
            axis=axis,
            fourier=(False, True),
        )
        estimate = torch.clamp(estimate * correction, min=0)
        if regularization > 1:
            estimate = median_filter(
                estimate, window_size=regularization, dims=[0], mode="replicate"
            )
    return estimate
