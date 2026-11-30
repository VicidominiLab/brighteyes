import pytest
import torch
from torch.fft import fftn

from brighteyes.common import median_filter, partial_convolution, richardson_lucy


def _birfi_loop(
    y: torch.Tensor,
    kernel: torch.Tensor,
    kernel_t: torch.Tensor,
    iterations: int,
    eps: float,
    regularization: int,
) -> torch.Tensor:
    # the loop of Birfi.richardson_lucy_deconvolution before the merge
    x_est = torch.ones_like(y)
    for _ in range(iterations):
        conv = partial_convolution(
            x_est, kernel, dim1="xc", dim2="x", axis="x", fourier=(False, True)
        )
        conv = torch.clamp(conv, min=eps)
        relative_blur = y / conv
        correction = partial_convolution(
            relative_blur,
            kernel_t,
            dim1="xc",
            dim2="x",
            axis="x",
            fourier=(False, True),
        )
        x_est = x_est * correction
        x_est = torch.clamp(x_est, min=0)
        if regularization > 1:
            x_est = median_filter(
                x_est, window_size=regularization, dims=[0], mode="replicate"
            )
    return x_est


def _histogram_loop(
    y: torch.Tensor,
    kernel_fft: torch.Tensor,
    kernel_t_fft: torch.Tensor,
    iterations: int,
    eps: float,
    regularization: int,
) -> torch.Tensor:
    # the loop FLISM's richardson_lucy_deconvolution and calibration's
    # IRF_from_data_deconvolution both ran before the merge
    irf_est = torch.ones_like(y)
    for _ in range(iterations):
        conv = partial_convolution(
            irf_est, kernel_fft, dim1="t", dim2="t", axis="t", fourier=(False, True)
        )
        conv = torch.clamp(conv, min=eps)
        relative_blur = y / conv
        correction = partial_convolution(
            relative_blur,
            kernel_t_fft,
            dim1="t",
            dim2="t",
            axis="t",
            fourier=(False, True),
        )
        irf_est = torch.clamp(irf_est * correction, min=0)
        if regularization > 1:
            irf_est = median_filter(
                irf_est, window_size=regularization, dims=[0], mode="replicate"
            )
    return irf_est


@pytest.mark.parametrize(
    ("dtype", "shape", "labels", "eps"),
    [
        (torch.float32, (64, 3), ("xc", "x"), 1e-4),
        (torch.float64, (64,), ("t", "t"), 1e-8),
    ],
    ids=["birfi", "flism and calibration"],
)
def test_richardson_lucy_matches_the_loops_it_replaces(
    dtype: torch.dtype, shape: tuple[int, ...], labels: tuple[str, str], eps: float
) -> None:
    """Deconvolve bit for bit as the BIRFI, FLISM and calibration loops did."""
    generator = torch.Generator().manual_seed(0)
    time = torch.arange(64, dtype=dtype)
    kernel = torch.exp(-time / 6.0)
    data = torch.poisson(
        100 * torch.rand(shape, dtype=dtype, generator=generator), generator
    )
    kernel_fft = fftn(kernel, dim=0)
    kernel_flipped_fft = fftn(kernel.flip(0), dim=0)
    loop = _birfi_loop if labels == ("xc", "x") else _histogram_loop
    for regularization in (1, 3):
        expected = loop(data, kernel_fft, kernel_flipped_fft, 30, eps, regularization)
        result = richardson_lucy(
            data, kernel_fft, kernel_flipped_fft, 30, eps, regularization, labels
        )
        assert result.dtype == dtype
        assert torch.equal(result, expected)
