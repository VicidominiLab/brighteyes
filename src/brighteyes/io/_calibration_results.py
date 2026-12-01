# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/graph_tools.py at 85f0d96.
"""Read the calibration results stored in a calibrated BrightEyes MCS file."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import h5py
import numpy as np
from numpy.typing import NDArray

from ._hdf5 import first_dataset

if TYPE_CHECKING:
    from collections.abc import Sequence
    from os import PathLike

Array = NDArray[Any]
FloatArray = NDArray[np.float64]


def _calibration_group(handle: Any, product: str = "spad") -> Any:
    product = str(product).strip("/") or "spad"
    product = {
        "data": "spad",
        "spad": "spad",
        "raw/spad": "spad",
        "data_channels_extra": "aux",
        "aux": "aux",
        "raw/aux": "aux",
    }.get(product, product)
    candidates = [
        f"calibration/results/{product}",
    ]

    for candidate in candidates:
        if candidate in handle:
            return handle[candidate]
    tried = ", ".join(candidates)
    raise KeyError(f"could not find calibration product {product!r}; tried {tried}")


def _read_dataset_any(group: Any, paths: Sequence[str], default: Any = None) -> Any:
    dataset = first_dataset(group, paths)
    if dataset is not None:
        return np.asarray(dataset[...])
    if default is not None:
        return default
    tried = ", ".join(paths)
    raise KeyError(f"could not find any dataset under {group.name}: {tried}")


def load_calibration_summary(
    file_path: str | PathLike[str], product: str = "spad"
) -> dict[str, Array]:
    """Load a calibration summary table from canonical BrightEyes HDF5 groups."""
    with h5py.File(file_path, "r") as handle:
        group = _calibration_group(handle, product)
        channel = _read_dataset_any(group, ("channels/index",))
        channel_skew = _read_dataset_any(group, ("timing/channel_skew_bins",))
        channel_skew_err = _read_dataset_any(
            group,
            ("timing/channel_skew_err_bins",),
            default=np.full_like(channel_skew, np.nan, dtype=float),
        )
        delay_correction_ns = _read_dataset_any(group, ("timing/delay_correction_ns",))
        delay_correction_err_ns = _read_dataset_any(
            group,
            ("timing/delay_correction_err_ns",),
            default=np.full_like(delay_correction_ns, np.nan, dtype=float),
        )
        tau_ns = _read_dataset_any(group, ("fit/tau_ns",))
        tau_err_ns = _read_dataset_any(group, ("fit/tau_err_ns",))
        tau_reference_ns = _read_dataset_any(group, ("fit/tau_reference_ns",))
        residual_error = _read_dataset_any(group, ("fit/residual_error",))

    return {
        "channel": channel,
        "index": channel,
        "channel_skew": channel_skew,
        "channel_skew_bins": channel_skew,
        "channel_skew_err": channel_skew_err,
        "channel_skew_err_bins": channel_skew_err,
        "delay_correction_ns": delay_correction_ns,
        "delay_correction_err_ns": delay_correction_err_ns,
        "tau_ns": tau_ns,
        "tau_err_ns": tau_err_ns,
        "tau_reference_ns": tau_reference_ns,
        "residual_error": residual_error,
    }


def load_calibration_fit_traces(
    file_path: str | PathLike[str],
    product: str = "spad",
    channel: int | None = None,
    channel_position: int | None = None,
) -> dict[str, FloatArray]:
    """Load per-channel calibration traces from canonical BrightEyes HDF5 groups."""
    with h5py.File(file_path, "r") as handle:
        group = _calibration_group(handle, product)
        channel_index = _read_dataset_any(group, ("channels/index",))
        if channel_position is None:
            if channel is None:
                channel_position = 0
            else:
                matches = np.flatnonzero(channel_index == int(channel))
                if matches.size == 0:
                    raise KeyError(
                        f"channel {channel!r} is not present in {group.name}"
                    )
                channel_position = int(matches[0])
        channel_position = int(channel_position)

        trace_paths = {
            "measured_trace": ("fit/measured_trace",),
            "reference_trace": ("fit/reference_trace",),
            "aligned_reference_trace": ("aligned/reference_trace",),
            "irf_trace": ("fit/irf_trace",),
            "aligned_irf_trace": ("aligned/irf_trace",),
            "fitted_trace": ("fit/fitted_trace",),
        }
        traces = {}
        for name, paths in trace_paths.items():
            try:
                stack = _read_dataset_any(group, paths)
            except KeyError:
                continue
            traces[name] = np.asarray(stack[:, channel_position], dtype=float)

    return traces
