import torch
from torch.fft import fftn, ifftn, ifftshift

from brighteyes.common import partial_convolution


def _partial_convolution_fft(
    volume: torch.Tensor,
    kernel: torch.Tensor,
    dim1: str,
    dim2: str,
    axis: str,
    fourier: tuple[bool, bool] = (False, False),
) -> torch.Tensor:
    # the body Alignment.partial_convolution_fft had before the merge
    dim3 = dim1 + dim2
    dim3 = "".join(sorted(set(dim3), key=dim3.index))
    dims = [dim1, dim2, dim3]
    axis_list = [[d.find(c) for c in axis] for d in dims]
    volume_fft = fftn(volume, dim=axis_list[0]) if not fourier[0] else volume
    kernel_fft = fftn(kernel, dim=axis_list[1]) if not fourier[1] else kernel
    conv = torch.einsum(f"{dim1},{dim2}->{dim3}", volume_fft, kernel_fft)
    conv = ifftn(conv, dim=axis_list[2])
    conv = ifftshift(conv, dim=axis_list[2])
    return torch.real(conv)


def test_partial_convolution_matches_the_calibration_copy() -> None:
    """Convolve as Alignment.partial_convolution_fft did, transformed inputs included."""
    generator = torch.Generator().manual_seed(0)
    volume = torch.rand(8, 6, dtype=torch.float64, generator=generator)
    kernel = torch.rand(8, dtype=torch.float64, generator=generator)
    assert torch.equal(
        partial_convolution(volume, kernel, "tc", "t", "t"),
        _partial_convolution_fft(volume, kernel, "tc", "t", "t"),
    )
    kernel_fft = fftn(kernel, dim=0)
    assert torch.equal(
        partial_convolution(volume, kernel_fft, "tc", "t", "t", fourier=(False, True)),
        _partial_convolution_fft(volume, kernel_fft, "tc", "t", "t", (False, True)),
    )
