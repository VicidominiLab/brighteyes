# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Deconv_lib.py at d799720.
"""Image deconvolution algorithms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.fft import next_fast_len

from ...common import pad_spatial, select_device, unpad_spatial

if TYPE_CHECKING:
    from .._types import Array


# TODO: remove or understand
# why it is separate, and fold
# into a single function
def richardson_lucy_multi_image(
    h: Array,
    i: Array,
    bkg: Array | None = None,
    max_iter: int = 50,
    pad: int | None = None,
    epsilon: float | None = None,
    reg: float = 0,
    out: str = "last",
    device: str | torch.device = "auto",
) -> Array | None:
    """Run Richardson-Lucy deconvolution on multiple images.

    Every image of `i`, one per entry of its last axis, is a view of one
    object through the matching PSF of `h`. Each iteration convolves the
    estimate with every PSF as a zero-padded convolution cropped to the image,
    computed in Fourier space one channel at a time, so the memory it needs
    does not grow with the number of channels.

    Parameters
    ----------
    device
        Where to compute, as
        [`select_device`][brighteyes.common.select_device] reads it. The
        result is a NumPy array either way.
    """
    if pad is not None:
        h = pad_spatial(h, pad)
        i = pad_spatial(i, pad)

    if out == "all":
        sz = [max_iter] + list(i.shape[:-1])
        obj_all = np.empty(sz)

    N = i.shape[-1]

    if epsilon is None:
        epsilon = np.finfo(float).eps

    h = h / np.sum(h)  # PSF normalization

    target = select_device(device)

    def channels_first(array: Array) -> torch.Tensor:
        return torch.as_tensor(
            np.ascontiguousarray(np.moveaxis(array, -1, 0)),
            dtype=torch.float64,
            device=target,
        )

    spatial = i.shape[:-1]
    dims = tuple(range(-len(spatial), 0))
    # the size of the full convolution, raised to one the transform is fast at
    full = [image + psf - 1 for image, psf in zip(spatial, h.shape[:-1], strict=True)]
    fast = [next_fast_len(size, real=True) for size in full]
    # the part of the full convolution that convolve(..., mode="same") keeps
    same = tuple(
        slice((size - image) // 2, (size - image) // 2 + image)
        for size, image in zip(full, spatial, strict=True)
    )
    # the transform of a flipped PSF is the conjugate of the PSF's transform
    # times this phase, so the flipped PSFs are never transformed
    flip = torch.ones((), dtype=torch.complex128, device=target)
    for axis, (size, psf) in enumerate(zip(fast, h.shape[:-1], strict=True)):
        count = size // 2 + 1 if axis == len(fast) - 1 else size
        frequency = torch.arange(count, dtype=torch.float64, device=target)
        phase = torch.exp(-2j * torch.pi * frequency * (psf - 1) / size)
        flip = flip[..., None] * phase
    psf_stack = channels_first(h)
    image = channels_first(i)
    # without a background, one zero per channel stands for an image of zeros
    background = (
        torch.zeros(N, dtype=torch.float64, device=target)
        if bkg is None
        else channels_first(bkg)
    )

    obj = torch.ones(spatial, dtype=torch.float64, device=target)  # Initialization

    k = 0
    print("Multi-image deconvolution:")
    while k < max_iter:
        obj_fft = torch.fft.rfftn(obj, s=fast, dim=dims)
        tmp_fft = torch.zeros_like(obj_fft)

        for n in range(N):
            h_fft = torch.fft.rfftn(psf_stack[n], s=fast, dim=dims)
            conv = torch.fft.irfftn(obj_fft * h_fft, s=fast, dim=dims)[same]
            conv = conv + background[n]
            A = torch.where(conv < epsilon, 0.0, image[n] / conv)
            tmp_fft += torch.fft.rfftn(A, s=fast, dim=dims) * (h_fft.conj() * flip)

        tmp = torch.fft.irfftn(tmp_fft, s=fast, dim=dims)[same]
        obj = obj * tmp / (1 + reg * obj)  # * s[n]

        if out == "all":
            obj_all[k] = obj.cpu().numpy()

        k += 1

    result = obj.cpu().numpy()
    if pad is not None:
        if out == "last":
            result = unpad_spatial(result, pad)
        elif out == "all":
            obj_all = obj_all[:, pad:-pad, pad:-pad, ...]

    if out == "last":
        return result
    elif out == "all":
        return obj_all
    return None
