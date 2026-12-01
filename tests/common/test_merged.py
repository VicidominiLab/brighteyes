import numpy as np
import pytest
import torch
from scipy import ndimage
from torch.fft import fftn, ifftn, ifftshift

from brighteyes.common import (
    bin_pixels,
    hann_window_2d,
    median_filter,
    pad_tensor,
    partial_convolution,
    shift_fourier,
    shift_linear,
)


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


def _block_sum(data: np.ndarray, n: int, first: int) -> np.ndarray:
    moved = np.moveaxis(data, (first, first + 1), (0, 1))
    rows, columns = moved.shape[0] // n, moved.shape[1] // n
    total = np.empty((rows, columns, *moved.shape[2:]), dtype=data.dtype)
    for i in range(rows):
        for j in range(columns):
            block = moved[i * n : (i + 1) * n, j * n : (j + 1) * n]
            total[i, j] = block.sum(axis=(0, 1))
    return np.moveaxis(total, (0, 1), (first, first + 1))


def test_pad_tensor_takes_mode_by_position_and_keyword() -> None:
    """Reflect a tensor the same way whether the mode is positional or a keyword."""
    x = torch.arange(30.0).reshape(6, 5)
    expected = x[[2, 1, 0, 1, 2, 3, 4, 5, 4, 3, 2]]
    assert torch.equal(pad_tensor(x, 2, 3, 0, "reflect"), expected)
    assert torch.equal(pad_tensor(x, 2, 3, 0, mode="reflect"), expected)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_median_filter_keeps_the_dtype(dtype: torch.dtype) -> None:
    """Filter float32 and float64 tensors as SciPy's mirrored median does."""
    values = np.random.default_rng(0).normal(size=(9, 7))
    x = torch.as_tensor(values, dtype=dtype)
    filtered = median_filter(x, 3, dims=[0])
    expected = ndimage.median_filter(x.numpy(), size=(3, 1), mode="mirror")
    assert filtered.dtype == dtype
    assert np.array_equal(filtered.numpy(), expected)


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


def test_hann_window_takes_rows_first() -> None:
    """Return a window with the rows and columns given, as both old hann2d forms did."""
    window = hann_window_2d((5, 8))
    assert window.shape == (5, 8)
    np.testing.assert_allclose(
        window, np.outer(np.hanning(5), np.hanning(8)), rtol=0, atol=1e-15
    )


def test_shift_linear_wraps_to_the_first_bin() -> None:
    """Interpolate the first bin between the last and the first on a cyclic shift."""
    h = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
    shifted = shift_linear(h, 0.5)
    assert shifted[0] == (h[4] + h[0]) / 2 == 8
    np.testing.assert_array_equal(shifted[1:], (h[:-1] + h[1:]) / 2)


def test_shift_fourier_shifts_a_1d_histogram() -> None:
    """Roll a 1D histogram by a whole number of bins."""
    h = np.exp(-np.arange(16) / 3.0)
    np.testing.assert_allclose(
        shift_fourier(h, -2 / h.size), np.roll(h, 2), rtol=0, atol=1e-12
    )


def test_bin_pixels_sums_whole_blocks() -> None:
    """Sum every pixel of each block, on spatial axes of different lengths."""
    rng = np.random.default_rng(0)
    image = rng.poisson(5.0, size=(7, 10)).astype(float)
    stack = rng.poisson(5.0, size=(1, 2, 7, 10, 4, 3)).astype(float)
    for data, first in ((image, 0), (stack, 2)):
        binned = bin_pixels(data, 3)
        assert binned is not None
        assert np.array_equal(binned, _block_sum(data, 3, first))


def test_bin_pixels_does_not_wrap_small_integer_counts() -> None:
    """Sum a block of 8-bit counts past 255 without wrapping around."""
    binned = bin_pixels(np.full((8, 8), 255, dtype=np.uint8), 4)
    assert binned is not None
    assert np.array_equal(binned, np.full((2, 2), 16 * 255))
