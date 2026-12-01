# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Tools_lib.py at d799720.
# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Deconv_lib.py at d799720.
# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/alignment.py at 821248e.
# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/graph.py at 821248e.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/tools_phasor.py at 85f0d96.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/graph_tools.py at 85f0d96.
"""Array helpers shared by imaging and calibration code."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, SupportsFloat, cast

import numpy as np
import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, DTypeLike, NDArray


def as_numpy(x: ArrayLike, dtype: DTypeLike | None = None) -> np.ndarray:
    """Return `x` as a NumPy array.

    A tensor, on any device, is detached and copied to the CPU first. The
    array is converted to `dtype` when one is given, without a copy when it
    already has that dtype.
    """
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    x = np.asarray(x)
    if dtype is not None:
        x = x.astype(dtype, copy=False)
    return x


def as_tensor(
    x: ArrayLike,
    dtype: torch.dtype | None = None,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Return `x` as a torch tensor.

    A tensor is detached and cloned, then moved to `device` and converted to
    `dtype` when they are given. Anything else goes through `np.asarray`.
    """
    if torch.is_tensor(x):
        tensor = x.detach().clone()
        if device is not None:
            tensor = tensor.to(device)
        if dtype is not None:
            tensor = tensor.to(dtype=dtype)
        return tensor
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=device)


def centroid(data: ArrayLike) -> float:
    """Return the intensity-weighted centroid index of a 1D histogram.

    A histogram whose sum is not positive and finite gives NaN.
    """
    hist = as_numpy(data, dtype=float)
    total = np.sum(hist)
    if not np.isfinite(total) or total <= 0:
        return np.nan
    return float(np.sum(np.arange(hist.size, dtype=float) * hist) / total)


def normalize_histogram(histogram: ArrayLike) -> np.ndarray:
    """Return a unit-sum copy of a histogram, or zeros when it cannot be normalized."""
    histogram = np.asarray(histogram, dtype=float)
    total = np.sum(histogram)
    if not np.isfinite(total) or total <= 0:
        return np.zeros_like(histogram, dtype=float)
    # numpy types the division of an array by a scalar sum as Any
    return cast("np.ndarray", histogram / total)


def pad_tensor(
    x: torch.Tensor,
    pad_left: int,
    pad_right: int,
    dim: int,
    mode: str = "reflect",
) -> torch.Tensor:
    """Pad `x` along `dim`.

    Parameters
    ----------
    mode
        `"reflect"` mirrors the values next to each edge without repeating
        the edge, `"replicate"` repeats the edge value and `"constant"` pads
        with zeros.

    Raises
    ------
    ValueError
        If `mode` is none of the three and the padding is not empty.
    """
    if pad_left == 0 and pad_right == 0:
        return x

    length = x.shape[dim]

    match mode:
        case "reflect":
            left_idx = torch.arange(pad_left, 0, -1, device=x.device)
            right_idx = torch.arange(
                length - 2, length - pad_right - 2, -1, device=x.device
            )
        case "replicate":
            left_idx = torch.zeros(pad_left, dtype=torch.long, device=x.device)
            right_idx = torch.full(
                (pad_right,), length - 1, dtype=torch.long, device=x.device
            )
        case "constant":
            pad_shape = list(x.shape)
            pad_shape[dim] = pad_left + pad_right
            constant_pad = torch.zeros(pad_shape, dtype=x.dtype, device=x.device)
            return torch.cat(
                [
                    constant_pad.narrow(dim, 0, pad_left),
                    x,
                    constant_pad.narrow(dim, pad_left, pad_right),
                ],
                dim=dim,
            )
        case _:
            raise ValueError(f"Unsupported padding mode: {mode}")

    pad_left_tensor = x.index_select(dim, left_idx)
    pad_right_tensor = x.index_select(dim, right_idx)
    return torch.cat([pad_left_tensor, x, pad_right_tensor], dim=dim)


def median_filter(
    x: torch.Tensor,
    window_size: int | Sequence[int] = 3,
    dims: Sequence[int] | None = None,
    mode: str = "reflect",
) -> torch.Tensor:
    """Apply a moving median to `x` along each of `dims` in turn.

    The edges are padded as [`pad_tensor`][brighteyes.common.pad_tensor] pads
    them with `mode`, so the result has the shape and dtype of `x`.

    Parameters
    ----------
    window_size
        Odd window length, one for every dimension or one per entry of `dims`.
    dims
        Dimensions to filter; every dimension by default.

    Raises
    ------
    ValueError
        If `window_size` has another length than `dims` or holds an even
        length.
    """
    if dims is None:
        dims = list(range(x.ndim))

    if isinstance(window_size, int):
        window_size = [window_size] * len(dims)
    elif len(window_size) != len(dims):
        raise ValueError("window_size must be scalar or match len(dims)")

    for w in window_size:
        if w % 2 == 0:
            raise ValueError(f"All window sizes must be odd, got {w}")

    out = x
    for d, w in zip(dims, window_size):
        pad_left = (w - 1) // 2
        pad_right = w // 2
        out = pad_tensor(out, pad_left, pad_right, d, mode=mode)
        out = out.unfold(d, w, 1).median(dim=-1).values

    return out


def shift_linear(
    data: ArrayLike, shift_value: SupportsFloat, cyclic: bool = True
) -> np.ndarray:
    """Shift a histogram by a fractional number of bins.

    Each bin takes the linear interpolation of the input at its index minus
    `shift_value`. With `cyclic` the histogram wraps around, so a bin shifted
    in across the start interpolates between the last bin and the first;
    without it, bins shifted in from outside the histogram are 0.
    """
    hist = as_numpy(data, dtype=float)
    x = np.arange(hist.shape[0], dtype=float) - float(shift_value)
    if not cyclic:
        # numpy types the interpolation of a histogram as Any
        return cast(
            "np.ndarray",
            np.interp(x, np.arange(hist.shape[0]), hist, left=0.0, right=0.0),
        )

    j0 = np.floor(x).astype(np.intp)
    alpha = x - j0
    j1 = j0 + 1
    # numpy types arithmetic on the indexed histogram as Any
    return cast(
        "np.ndarray",
        (1.0 - alpha) * hist[j0 % hist.shape[0]] + alpha * hist[j1 % hist.shape[0]],
    )


def shift_fourier(data: NDArray[Any], shift_angle: float = 0.0) -> NDArray[np.float64]:
    """Shift histograms by a phase ramp on their Fourier transform.

    The transform runs along the last axis, and the result is the modulus of
    the inverse transform. A 1D histogram of `n` bins moves cyclically by
    `-shift_angle * n` bins. With more dimensions the ramp follows the index
    of the first axis.
    """
    fft_hists = np.fft.fft(data)
    if len(data.shape) == 1:
        w = np.arange(data.shape[0])
    elif len(data.shape) > 1:
        w = np.asarray([np.arange(data.shape[0])] * data.shape[1]).T
    return cast(
        "NDArray[np.float64]",
        np.abs(np.fft.ifft(fft_hists * np.exp(1j * 2 * np.pi * shift_angle * w))),
    )


def bin_pixels(data: NDArray[Any], n: int = 4) -> NDArray[Any] | None:
    """Sum the pixels of each `n` by `n` block of the two spatial axes.

    A 2D image has its spatial axes first, and a 6D stack in the order
    (repetition, z, x, y, time, channel) has them third and fourth. Each
    spatial axis is cropped to a multiple of `n` first. Integers narrower than
    64 bits are summed in 64-bit integers, so a block of small counts does not
    wrap around, and floating-point data keeps its dtype. An `n` of 1 or less
    returns `data` unchanged, and an array of any other number of dimensions
    gives `None`.
    """
    if n <= 1:
        return data
    match data.ndim:
        case 2:
            first = 0
        case 6:
            first = 2
        case _:
            return None
    shape = data.shape
    rows, columns = shape[first] // n, shape[first + 1] // n
    cropped = data[(slice(None),) * first + (slice(rows * n), slice(columns * n))]
    blocks = cropped.reshape(shape[:first] + (rows, n, columns, n) + shape[first + 2 :])
    return cast("NDArray[Any]", blocks.sum(axis=(first + 1, first + 3)))


def flatten_finite(
    a: NDArray[Any], b: NDArray[Any] | None = None
) -> NDArray[Any] | tuple[NDArray[Any], NDArray[Any]]:
    """Flatten arrays and drop the entries that are not numbers.

    With one array, every entry that is not finite goes. With two arrays of
    the same size, an entry goes from both when either holds NaN there.
    """
    a = a.flatten()
    # boolean indexing is typed as Any
    if b is None:
        return cast("NDArray[Any]", a[np.isfinite(a)])
    b = b.flatten()
    keep = np.logical_not(np.logical_or(np.isnan(a), np.isnan(b)))
    return cast("NDArray[Any]", a[keep]), cast("NDArray[Any]", b[keep])


def crop_border(array: ArrayLike, crop: int = 0) -> NDArray[Any]:
    """Crop the last two axes of an array by `crop` pixels on each border.

    Raises
    ------
    ValueError
        If the array has fewer than two dimensions, or `crop` leaves no pixel.
    """
    array = np.asarray(array)
    crop = int(crop)
    if crop <= 0:
        return array
    if array.ndim < 2:
        raise ValueError("array must be at least 2D")
    if array.shape[-2] <= 2 * crop or array.shape[-1] <= 2 * crop:
        raise ValueError(f"crop={crop} is too large for shape {array.shape}")
    return array[..., crop:-crop, crop:-crop]


def pad_spatial(img: NDArray[Any], pad_width: int) -> NDArray[Any]:
    """Pad every axis of an image stack but the last with `pad_width` zeros."""
    pad = [[pad_width, pad_width]] * (img.ndim - 1)
    pad.append([0, 0])

    img_pad = np.pad(img, pad, mode="constant")

    return img_pad


def unpad_spatial(img: NDArray[Any], pad_width: int) -> NDArray[Any]:
    """Remove `pad_width` pixels from each border of the first two axes."""
    img_unpad = img[pad_width:-pad_width, pad_width:-pad_width, ...]
    return img_unpad


def reorder_axes(
    dset: NDArray[Any], inOrder: str, outOrder: str = "rzxytc"
) -> NDArray[Any]:
    """Reorder the axes of a dataset from one labelling to another.

    Each axis is labelled by one character. A label of `outOrder` missing
    from `inOrder` becomes an axis of length one, and a label of `inOrder`
    missing from `outOrder` keeps only its first entry.
    """
    data = dset.copy()

    Nout = len(outOrder)
    Ndim = len(inOrder)

    if Ndim < Nout:
        # check where the current dimensions are located
        idx = np.empty(Nout)
        for n, c in enumerate(outOrder):
            idx[n] = np.char.find(inOrder, c)
        idx = idx.astype("int")

        # add missing dimensions
        new_axis_slices: list[slice | None] = []
        for i in idx:
            if i == -1:
                new_axis_slices.append(np.newaxis)
            else:
                new_axis_slices.append(np.s_[:])

        data = data[tuple(new_axis_slices)]

        # reorder final dimensions
        idx2 = np.empty(Ndim)
        for n, c in enumerate(inOrder):
            idx2[n] = np.char.find(outOrder, c)
        idx2 = idx2.astype("int")

        order = idx.copy()
        order[np.where(idx != -1)] = idx2
        order[np.where(idx == -1)] = np.argwhere(idx == -1).flatten()

        data = np.moveaxis(data, np.arange(Nout), order)

    else:
        # check where the dimensions are located
        idx = np.empty(Ndim)
        for n, c in enumerate(inOrder):
            idx[n] = np.char.find(outOrder, c)
        idx = idx.astype("int")

        # remove undesired dimensions
        existing_axis_slices: list[slice | int] = []
        for i in idx:
            if i == -1:
                existing_axis_slices.append(np.s_[0])
            else:
                existing_axis_slices.append(np.s_[:])

        data = data[tuple(existing_axis_slices)]

        # reorder remaining dimensions
        order = idx[idx != -1]
        data = np.moveaxis(data, np.arange(Nout), order)

    return data


def crop_edges(
    dset: NDArray[Any], npx: int = 10, edges: str = "l", order: str = "rzxytc"
) -> NDArray[Any]:
    """Crop `npx` pixels from the chosen edges of the xy plane.

    Parameters
    ----------
    edges
        The edges to crop: any of `l` and `r` for the start and end of x, and
        `u` and `d` for those of y.
    order
        The axis labels of `dset`, as [`reorder_axes`][brighteyes.common.reorder_axes]
        reads them.
    """
    default_order = "rzxytc"

    dset_cropped = reorder_axes(dset, inOrder=order, outOrder=default_order)

    if "l" in edges:
        dset_cropped = dset_cropped[..., npx:, :, :, :]

    if "r" in edges:
        dset_cropped = dset_cropped[..., :-npx, :, :, :]

    if "u" in edges:
        dset_cropped = dset_cropped[..., :, npx:, :, :]

    if "d" in edges:
        dset_cropped = dset_cropped[..., :, :-npx, :, :]

    return reorder_axes(dset_cropped, inOrder=default_order, outOrder=order)


def downsample(dset: NDArray[Any], ds: int = 2, order: str = "rzxytc") -> NDArray[Any]:
    """Keep every `ds`-th pixel of the xy plane.

    Parameters
    ----------
    order
        The axis labels of `dset`, as [`reorder_axes`][brighteyes.common.reorder_axes]
        reads them.
    """
    default_order = "rzxytc"

    dset = reorder_axes(dset, inOrder=order, outOrder=default_order)

    dset_ds = dset[..., ::ds, ::ds, :, :]

    return reorder_axes(dset_ds, inOrder=default_order, outOrder=order)


def upsample(
    dset: NDArray[Any], us: int = 2, npx: str = "even", order: str = "rzxytc"
) -> NDArray[Any]:
    """Spread the xy plane over a grid `us` times finer, filling the gaps with zeros.

    Parameters
    ----------
    npx
        `"even"` makes each axis `us` times longer, `"odd"` one pixel shorter
        than that.
    order
        The axis labels of `dset`, as [`reorder_axes`][brighteyes.common.reorder_axes]
        reads them.
    """
    default_order = "rzxytc"

    dset = reorder_axes(dset, inOrder=order, outOrder=default_order)

    sz = dset.shape

    match npx:
        case "even":
            sz_us = np.asarray(sz)
            sz_us[2] = sz_us[2] * us
            sz_us[3] = sz_us[3] * us
        case "odd":
            sz_us = np.asarray(sz)
            sz_us[2] = sz_us[2] * us - 1
            sz_us[3] = sz_us[3] * us - 1

    dset_us = np.zeros(sz_us)
    dset_us[..., ::us, ::us, :, :] = dset

    return reorder_axes(dset_us, inOrder=default_order, outOrder=order)
