# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/simulation/utils.py at d799720.
# Origin: VicidominiLab/birfi, src/birfi/utils.py at 4ea6c4d.
# Origin: VicidominiLab/s2ISM, src/s2ism/s2ism.py at 10bb5fc.
"""Convolution along named axes with Fourier transforms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch.fft import fftn, ifftn, ifftshift, irfftn, rfftn

if TYPE_CHECKING:
    from collections.abc import Sequence


def partial_convolution(
    volume: torch.Tensor,
    kernel: torch.Tensor,
    dim1: str = "ijk",
    dim2: str = "jkl",
    axis: str = "jk",
    fourier: tuple[bool, bool] = (False, False),
) -> torch.Tensor:
    """Convolve two tensors along selected axes using Fourier transforms.

    Return the real part of the inverse transform after shifting it along
    the convolution axes. Output axes follow `dim1`, then any labels from
    `dim2` that do not already appear in `dim1`.

    Parameters
    ----------
    volume
        Input data to convolve with the kernel.
    kernel
        Convolution kernel. For each convolution axis, use the same length
        as the volume or a length that can broadcast to it.
    dim1
        Axis labels for `volume`, one character per dimension in tensor order.
    dim2
        Axis labels for `kernel`, one character per dimension in tensor order.
        Use the same label for axes that should align.
    axis
        Labels of the axes to convolve along. Each must appear in both `dim1`
        and `dim2`.
    fourier
        Flags for `volume` and `kernel`, in that order. Set a flag to `True`
        if the corresponding input is already Fourier transformed along
        `axis`.
    """
    dim3 = dim1 + dim2
    dim3 = "".join(dict.fromkeys(dim3))

    dims = [dim1, dim2, dim3]
    axis_list = [[d.find(c) for c in axis] for d in dims]

    volume_fft = volume if fourier[0] else fftn(volume, dim=axis_list[0])
    kernel_fft = kernel if fourier[1] else fftn(kernel, dim=axis_list[1])

    conv = torch.einsum(f"{dim1},{dim2}->{dim3}", volume_fft, kernel_fft)
    conv = ifftn(conv, dim=axis_list[2])
    conv = ifftshift(conv, dim=axis_list[2])
    return torch.real(conv)


def partial_convolution_rfft(
    kernel: torch.Tensor,
    volume: torch.Tensor,
    dim1: str = "ijk",
    dim2: str = "jkl",
    axis: str = "jk",
    fourier: tuple[bool | int, bool | int] = (False, False),
    padding: Sequence[int] | None = None,
) -> torch.Tensor:
    """Convolve selected dimensions with real FFTs."""
    dim3 = dim1 + dim2
    dim3 = "".join(sorted(set(dim3), key=dim3.index))

    dims = [dim1, dim2, dim3]
    axis_list = [[d.find(c) for c in axis] for d in dims]

    if padding is None:
        padding = [volume.size(d) for d in axis_list[1]]

    if fourier[0] == False:
        kernel_fft = rfftn(kernel, dim=axis_list[0], s=padding)
    else:
        kernel_fft = kernel

    if fourier[1] == False:
        volume_fft = rfftn(volume, dim=axis_list[1], s=padding)
    else:
        volume_fft = volume

    conv = torch.einsum(f"{dim1},{dim2}->{dim3}", kernel_fft, volume_fft)

    conv = irfftn(conv, dim=axis_list[2], s=padding)  # inverse FFT of the product
    conv = ifftshift(
        conv, dim=axis_list[2]
    )  # Rotation of 180 degrees of the phase of the FFT
    conv = torch.real(conv)  # Clipping to zero the residual imaginary part

    return conv
