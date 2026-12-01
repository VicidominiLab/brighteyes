# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/h5_data_calibrator.py at 821248e.
"""Build the `/output` group of a BrightEyes MCS HDF5 file."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, SupportsIndex, cast

import h5py
import numpy as np

from ..common import select_device, sum_shifted_channels
from ._fingerprint import fingerprint_hash_attributes
from ._legacy import MCSMetadata, load_legacy_metadata
from ._writers import (
    BRIGHTEYES_H5_DATA_FORMAT_VERSION,
    BRIGHTEYES_H5_SCHEMA_NAME,
    BRIGHTEYES_H5_SCHEMA_VARIANT,
    ensure_output_group,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from os import PathLike

    from numpy.typing import ArrayLike

DATASET_KEY_ALIASES = {
    "data": ("data",),
    "spad": ("raw/spad",),
    "raw/spad": ("raw/spad",),
    "data_channels_extra": ("data_channels_extra",),
    "aux": ("raw/aux",),
    "raw/aux": ("raw/aux",),
    "data_analog": ("data_analog",),
    "analog": ("raw/analog",),
    "raw/analog": ("raw/analog",),
    "thumbnail": ("thumbnail",),
}

DEFAULT_OUTPUT_KEY = "output"
DEFAULT_SUM_CHANNELS_RUN_ID = "sum_channels_without_corrections_001"
DEFAULT_SUM_CHANNELS_WITH_SKEW_CORRECTION_RUN_ID = "sum_channels_001"
SUM_IRF_TRACE_OUTPUT_KIND = "sum_irf_trace"
SUM_REFERENCE_TRACE_OUTPUT_KIND = "sum_reference_trace"
DEFAULT_SUM_IRF_TRACE_ID = "sum_irf_001"
DEFAULT_SUM_REFERENCE_TRACE_ID = "sum_ref_001"
SUM_CHANNELS_AGGREGATION = "sum_channels_without_corrections"
SUM_CHANNELS_WITH_SKEW_CORRECTION_AGGREGATION = "sum_channels_with_skew_correction"
SUM_CHANNELS_TOOL_NAME = "Sum channels"
SUM_CHANNELS_WITH_SKEW_CORRECTION_TOOL_NAME = "Sum channels with skew correction"
DEFAULT_SPAD_DATA_KEYS = ("raw/spad",)
DEFAULT_AUX_DATA_KEYS = ("raw/aux",)
DEFAULT_ANALOG_DATA_KEYS = ("raw/analog",)
DEFAULT_PRIMARY_DATA_KEYS = DEFAULT_SPAD_DATA_KEYS
DEFAULT_EXTRA_DATA_KEYS = DEFAULT_AUX_DATA_KEYS
DEFAULT_MAX_BLOCK_BYTES = 128 * 1024 * 1024

AXIS_ORDERS = {
    6: {
        "source": "repetition,z,y,x,time_bin,channel",
        "virtual": "repetition,z,y,x,time_bin",
        "layout": "raster_6d",
        "subpixel_scan_mode": "none",
    },
    8: {
        "source": (
            "repetition,z,y,x,circular_repetition,circular_point,time_bin,channel"
        ),
        "virtual": ("repetition,z,y,x,circular_repetition,circular_point,time_bin"),
        "layout": "circular_8d",
        "subpixel_scan_mode": "circular",
    },
}


class OutputBuilder:
    """
    Add the BrightEyes `/output` group to an HDF5 file.

    The builder creates two kinds of output:

    - `/output/virtual_channels/<kind>/channel_<i>`: HDF5 virtual datasets
      grouped by `spad`, `aux`, and `analog` source kind that point to a
      single source channel without copying raw data.
    - `/output/<sum_channels_run_id>/products/spad`: the
      "sum_channels_without_corrections" output, computed by summing the SPAD
      data along the final channel axis. When auxiliary digital data are present
      and `include_aux_sum=True`, the auxiliary channels are also summed into
      `products/aux`.
    - `/output/<sum_channels_with_skew_correction_run_id>/products/spad`: the
      "sum_channels_with_skew_correction" output, stored by default as
      `/output/sum_channels_001/products/spad` and computed with
      [`sum_shifted_channels`][brighteyes.common.sum_shifted_channels] and the
      stored calibration `channel_skew` vector.

    Source datasets are read from the schema 0.0.6 paths `/raw/spad` and
    `/raw/aux` by default. Legacy root-level `/data` and
    `/data_channels_extra` input files can be read by explicitly passing
    `spad_data_key="data"` or `aux_data_key="data_channels_extra"`. The
    source datasets must use the BrightEyes
    channel-last layout:
    `[repetition, z, y, x, time_bin, channel]` or the circular 8D variant
    `[repetition, z, y, x, circular_repetition, circular_point, time_bin,
    channel]`.

    When `output_path` is `None`, the `/output` group is appended directly
    to `data_path`. Pass an explicit `output_path` to copy the input file
    first and write outputs to the copy.

    `shifted_sum_show_progress` is ignored; no progress bar is shown.
    """

    def __init__(
        self,
        data_path: str | PathLike[Any],
        output_path: str | PathLike[Any] | None = None,
        *,
        in_place: bool = False,
        overwrite: bool = True,
        output_key: str = DEFAULT_OUTPUT_KEY,
        spad_data_key: str | None = None,
        aux_data_key: str | None = None,
        primary_data_key: str | None = None,
        extra_data_key: str | None = None,
        create_virtual_channels: bool = True,
        create_sum_channels: bool = True,
        create_sum_channels_with_skew_correction: bool = True,
        sum_channels_run_id: str = DEFAULT_SUM_CHANNELS_RUN_ID,
        sum_channels_with_skew_correction_run_id: str = DEFAULT_SUM_CHANNELS_WITH_SKEW_CORRECTION_RUN_ID,
        channels: Iterable[SupportsIndex] | None = None,
        aux_channels: Iterable[SupportsIndex] | None = None,
        extra_channels: Iterable[SupportsIndex] | None = None,
        include_aux_sum: bool | None = None,
        include_extra_sum: bool = True,
        include_aux_shifted_sum: bool | None = None,
        include_extra_shifted_sum: bool = True,
        require_shifted_sum: bool = False,
        shifted_sum_backend: str = "auto",
        shifted_sum_chunk_size: int | None = None,
        shifted_sum_reverse_shifts: bool = True,
        shifted_sum_show_progress: bool = False,
        compression: str | int | None = "gzip",
        max_block_bytes: int = DEFAULT_MAX_BLOCK_BYTES,
    ) -> None:
        self.data_path = Path(data_path)
        self.output_path = Path(output_path) if output_path is not None else None
        self.in_place = bool(in_place)
        self.overwrite = bool(overwrite)
        self.output_key = str(output_key).strip("/") or DEFAULT_OUTPUT_KEY
        self.primary_data_key = self._override_if_not_none(
            primary_data_key, spad_data_key
        )
        self.extra_data_key = self._override_if_not_none(extra_data_key, aux_data_key)
        self.create_virtual_channels = bool(create_virtual_channels)
        self.create_sum_channels = bool(create_sum_channels)
        self.create_sum_channels_with_skew_correction = bool(
            create_sum_channels_with_skew_correction
        )
        self.sum_channels_run_id = str(sum_channels_run_id)
        self.sum_channels_with_skew_correction_run_id = str(
            sum_channels_with_skew_correction_run_id
        )
        self.channels = channels
        self.extra_channels = self._override_if_not_none(extra_channels, aux_channels)
        include_extra_sum = self._override_if_not_none(
            include_extra_sum, include_aux_sum
        )
        include_extra_shifted_sum = self._override_if_not_none(
            include_extra_shifted_sum,
            include_aux_shifted_sum,
        )
        self.include_extra_sum = bool(include_extra_sum)
        self.include_extra_shifted_sum = bool(include_extra_shifted_sum)
        self.require_shifted_sum = bool(require_shifted_sum)
        self.shifted_sum_backend = str(shifted_sum_backend)
        # an unknown device must stop the build before it replaces any output
        select_device(self.shifted_sum_backend)
        self.shifted_sum_chunk_size = shifted_sum_chunk_size
        self.shifted_sum_reverse_shifts = bool(shifted_sum_reverse_shifts)
        self.shifted_sum_show_progress = bool(shifted_sum_show_progress)
        self.compression = compression
        self.max_block_bytes = int(max_block_bytes)

        if self.max_block_bytes <= 0:
            raise ValueError("max_block_bytes must be positive")

    @staticmethod
    def _override_if_not_none(value: Any, *overrides: Any) -> Any:
        for override in overrides:
            if override is not None:
                value = override
        return value

    @staticmethod
    def _pixel_spacing_from_range(range_um: float, point_count: int) -> float:
        if not np.isfinite(range_um):
            return np.nan
        point_count = int(point_count)
        if point_count <= 0:
            return np.nan
        if point_count == 1:
            return 0.0
        return float(range_um) / float(point_count - 1)

    def _run_path(self, run_id: str, *parts: str) -> str:
        path_parts = [self.output_key, str(run_id).strip("/")]
        path_parts.extend(str(part).strip("/") for part in parts if part)
        return "/" + "/".join(path_parts)

    def _metadata_path(self, run_id: str) -> str:
        return self._run_path(run_id, "metadata")

    def _time_axis_path(self, run_id: str) -> str:
        return self._run_path(run_id, "axes/time_ns")

    def _product_path(self, run_id: str, product_name: str) -> str:
        return self._run_path(run_id, "products", product_name)

    @staticmethod
    def _trace_collection_defaults() -> dict[str, str]:
        return {
            "default_irf_trace_id": "",
            "default_ref_trace_id": "",
        }

    @staticmethod
    def _register_trace_output(
        output_group: h5py.Group, trace_kind: str, output_id: str, output_path: str
    ) -> None:
        default_attrs = {
            SUM_IRF_TRACE_OUTPUT_KIND: "default_irf_trace_id",
            SUM_REFERENCE_TRACE_OUTPUT_KIND: "default_ref_trace_id",
        }
        default_id_attr = default_attrs.get(trace_kind)
        if default_id_attr is None:
            return
        default_id = str(output_group.attrs.get(default_id_attr, ""))
        if not default_id or default_id in {output_id, output_path}:
            output_group.attrs[default_id_attr] = output_path

    def _create_common_run_groups(self, run_group: h5py.Group) -> None:
        run_group.create_group("intermediates")
        run_group.create_group("tables")
        provenance_group = run_group.create_group("provenance")
        self._set_attrs(
            provenance_group,
            {
                "command": "H5OutputBuilder.build",
                **self._source_file_hash_attrs(run_group.file),
            },
        )
        views_group = run_group.create_group("views")
        self._set_attrs(
            views_group, {"description": "Optional display-friendly products."}
        )

    def _default_output_path(self) -> Path:
        suffix = self.data_path.suffix or ".h5"
        return self.data_path.with_name(f"{self.data_path.stem}_output{suffix}")

    def _source_file_hash_attrs(
        self, handle: h5py.File | None = None
    ) -> dict[str, Any]:
        if handle is not None:
            return fingerprint_hash_attributes(handle, prefix="source_file")
        with h5py.File(self.data_path, "r") as source_handle:
            return fingerprint_hash_attributes(source_handle, prefix="source_file")

    def _prepare_output_file(self) -> Path:
        if self.in_place or self.output_path is None:
            if (
                self.output_path is not None
                and self.output_path.resolve() != self.data_path.resolve()
            ):
                raise ValueError(
                    "output_path must be omitted or equal to data_path when in_place=True"
                )
            return self.data_path

        output_path = self.output_path
        if output_path.resolve() == self.data_path.resolve():
            raise ValueError(
                "output_path must be different from data_path unless in_place=True"
            )
        if output_path.exists():
            if not self.overwrite:
                raise FileExistsError(f"output file already exists: {output_path}")
            output_path.unlink()
        shutil.copy2(self.data_path, output_path)
        return output_path

    @staticmethod
    def _metadata_get(metadata: Any, key: str, default: Any = None) -> Any:
        if metadata is None:
            return default
        if isinstance(metadata, dict):
            return metadata.get(key, default)
        if hasattr(metadata, "get"):
            try:
                return metadata.get(key, default)
            except TypeError:
                pass
        return getattr(metadata, key, default)

    @staticmethod
    def _prepare_attr_value(value: Any) -> Any:
        if value is None:
            return "None"
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (str, bytes)):
            return value
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)):
            return int(value)
        if isinstance(value, (float, np.floating)):
            return float(value)
        if isinstance(value, np.ndarray):
            if value.ndim == 0:
                return OutputBuilder._prepare_attr_value(value.item())
            if value.dtype.kind in {"i", "u", "f", "b"}:
                return value
            return json.dumps(value.tolist(), default=str)
        if isinstance(value, (list, tuple, dict, set)):
            return json.dumps(value, default=str)
        return str(value)

    @classmethod
    def _set_group_attrs(
        cls, group: h5py.Group | h5py.Dataset, attrs: Mapping[str, Any]
    ) -> None:
        for key, value in attrs.items():
            group.attrs[str(key)] = cls._prepare_attr_value(value)

    @classmethod
    def _metadata_float_first(
        cls, metadata: Any, keys: Iterable[str], default: float = np.nan
    ) -> float:
        for key in keys:
            value = cls._safe_float(cls._metadata_get(metadata, key, np.nan), np.nan)
            if np.isfinite(value):
                return value
        return default

    @classmethod
    def _spatial_axis_values(
        cls, count: int, range_um: float, offset_um: float
    ) -> tuple[np.ndarray, str]:
        count = int(count)
        range_um = cls._safe_float(range_um)
        offset_um = cls._safe_float(offset_um, 0.0)
        if count <= 0:
            return np.asarray([], dtype=np.float64), "index"
        if count == 1:
            return np.asarray([offset_um], dtype=np.float64), "um"
        if np.isfinite(range_um):
            half_range = float(range_um) / 2.0
            return (
                np.linspace(
                    offset_um - half_range,
                    offset_um + half_range,
                    count,
                    dtype=np.float64,
                ),
                "um",
            )
        return np.arange(count, dtype=np.float64), "index"

    @classmethod
    def _calibrated_offset_um(cls, metadata: Any, axis: str) -> float:
        offset_um = cls._metadata_float_first(
            metadata,
            (f"offset_{axis}_um", f"{axis}_offset_um"),
        )
        if np.isfinite(offset_um):
            return offset_um

        offset_v = cls._metadata_float_first(metadata, (f"offset_{axis}",))
        calibration_um_per_v = cls._metadata_float_first(metadata, (f"calib_{axis}",))
        if np.isfinite(offset_v) and np.isfinite(calibration_um_per_v):
            return float(offset_v * calibration_um_per_v)
        return np.nan

    @staticmethod
    def _dataset_key_candidates(key: Any) -> tuple[str, ...]:
        normalized = str(key).strip("/")
        aliases = DATASET_KEY_ALIASES.get(normalized, (normalized,))
        candidates: list[str] = []
        for candidate in (normalized, *aliases):
            candidate = str(candidate).strip("/")
            if candidate and candidate not in candidates:
                candidates.append(candidate)
        return tuple(candidates)

    @classmethod
    def _set_attrs(
        cls, node: h5py.Group | h5py.Dataset, attrs: Mapping[str, Any]
    ) -> None:
        cls._set_group_attrs(node, attrs)

    @staticmethod
    def _safe_float(value: Any, default: float = np.nan) -> float:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if not np.isfinite(number):
            return default
        return number

    @staticmethod
    def _safe_int(value: Any, default: int | None = None) -> int | None:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _package_version() -> str:
        try:
            return version("brighteyes")
        except PackageNotFoundError:
            return "unknown"

    @staticmethod
    def _utc_now() -> str:
        return (
            datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
        )

    @staticmethod
    def _read_mcs_metadata(
        path: str | PathLike[Any],
    ) -> MCSMetadata | None:
        try:
            return load_legacy_metadata(str(path))
        # a file the legacy reader cannot parse simply has no MCS metadata
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _get_existing_path(handle: h5py.File, candidates: Iterable[str]) -> str:
        for candidate in candidates:
            key = str(candidate).strip("/")
            if key in handle:
                return f"/{key}"
        return ""

    @staticmethod
    def _find_dataset(
        handle: h5py.File,
        explicit_key: str | None,
        default_candidates: Iterable[str],
        label: str,
        required: bool,
    ) -> h5py.Dataset | None:
        candidates = (
            [explicit_key] if explicit_key is not None else list(default_candidates)
        )
        for candidate in candidates:
            for key in OutputBuilder._dataset_key_candidates(candidate):
                if key not in handle:
                    continue
                obj = handle[key]
                if isinstance(obj, h5py.Dataset):
                    return obj
                if explicit_key is not None and key == str(explicit_key).strip("/"):
                    continue
        if required:
            tried = ", ".join(
                key
                for candidate in candidates
                for key in OutputBuilder._dataset_key_candidates(candidate)
            )
            raise KeyError(f"could not find {label} dataset; tried {tried}")
        return None

    @staticmethod
    def _validate_channel_last_dataset(dataset: h5py.Dataset, label: str) -> None:
        if dataset.ndim not in AXIS_ORDERS:
            raise ValueError(
                f"{label} dataset must be 6D or 8D with channel as the final axis, "
                f"got shape {dataset.shape}"
            )
        if dataset.shape[-2] <= 0 or dataset.shape[-1] <= 0:
            raise ValueError(
                f"{label} dataset must contain positive time and channel dimensions"
            )

    @staticmethod
    def _resolve_channels(
        channels: Iterable[SupportsIndex] | None, channel_count: int, label: str
    ) -> list[int]:
        if channels is None:
            return list(range(int(channel_count)))
        resolved = sorted({int(channel) for channel in channels})
        if len(resolved) == 0:
            raise ValueError(f"{label} must contain at least one channel")
        for channel in resolved:
            if channel < 0 or channel >= channel_count:
                raise IndexError(
                    f"{label} channel {channel} out of range for {channel_count} channels"
                )
        return resolved

    @staticmethod
    def _source_selection_string(ndim: int, channel_index: int) -> str:
        return "[" + ", ".join([":"] * (ndim - 1) + [str(channel_index)]) + "]"

    @staticmethod
    def _channel_indexer(
        channels: Sequence[int], channel_count: int
    ) -> slice | Sequence[int]:
        if channels == list(range(channel_count)):
            return slice(None)
        return channels

    @staticmethod
    def _default_sum_dtype(source_dtype: Any, channel_count: int) -> np.dtype[Any]:
        dtype = np.dtype(source_dtype)
        if dtype.kind == "u":
            max_sum = int(np.iinfo(dtype).max) * int(channel_count)
            if max_sum <= np.iinfo(np.uint32).max:
                return np.dtype("uint32")
            return np.dtype("uint64")
        if dtype.kind == "i":
            return np.dtype("int64")
        if dtype.kind == "f":
            return np.dtype("float64")
        return np.dtype("float64")

    @staticmethod
    def _time_axis(output_time_bins: int, time_bin_ns: float) -> tuple[np.ndarray, str]:
        if np.isfinite(time_bin_ns):
            return np.arange(output_time_bins, dtype=np.float64) * float(
                time_bin_ns
            ), "ns"
        return np.arange(output_time_bins, dtype=np.float64), "bin"

    def _source_info(self, dataset: h5py.Dataset, kind: str) -> dict[str, Any]:
        self._validate_channel_last_dataset(dataset, kind)
        axis_info = AXIS_ORDERS[dataset.ndim]
        channel_axis_paths = {
            "spad": "/raw/axes/detector_channel_index",
            "aux": "/raw/axes/aux_channel_index",
            "analog": "/raw/axes/analog_channel_index",
        }
        return {
            "dataset": dataset,
            "kind": kind,
            "path": dataset.name,
            "shape": tuple(dataset.shape),
            "channel_count": int(dataset.shape[-1]),
            "time_bins": int(dataset.shape[-2]),
            "channel_axis_path": channel_axis_paths.get(kind, ""),
            "source_axis_order": axis_info["source"],
            "output_axis_order": axis_info["virtual"],
            "data_layout": axis_info["layout"],
            "subpixel_scan_mode": axis_info["subpixel_scan_mode"],
            "units": "adc_counts" if kind == "analog" else "counts",
        }

    @staticmethod
    def _calibration_path_for_source(
        handle: h5py.File, source_info: Mapping[str, Any] | None
    ) -> str:
        if source_info is None:
            return ""
        candidates = [
            f"/calibration/results/{source_info['kind']}",
        ]
        if source_info["kind"] == "spad":
            candidates.append("/calibration/results/primary")
        elif source_info["kind"] == "aux":
            candidates.append("/calibration/results/extra")
        for candidate in candidates:
            if candidate.strip("/") in handle:
                return candidate
        return ""

    @classmethod
    def _find_child_dataset(
        cls, handle: h5py.File, parent_path: str, candidates: Iterable[str]
    ) -> tuple[h5py.Dataset | None, str]:
        if not parent_path:
            return None, ""
        parent_key = str(parent_path).strip("/")
        if parent_key not in handle:
            return None, ""
        parent = handle[parent_key]
        if not isinstance(parent, h5py.Group):
            return None, ""
        for candidate in candidates:
            key = str(candidate).strip("/")
            if key in parent and isinstance(parent[key], h5py.Dataset):
                dataset = parent[key]
                return dataset, dataset.name
        return None, ""

    def _resolve_channel_skew(
        self,
        handle: h5py.File,
        source_info: Mapping[str, Any],
        selected_channels: Sequence[int],
    ) -> tuple[np.ndarray | None, str, str]:
        calibration_path = self._calibration_path_for_source(handle, source_info)
        if not calibration_path:
            return None, "", f"no calibration group found for {source_info['path']}"

        channel_skew_dataset, channel_skew_path = self._find_child_dataset(
            handle,
            calibration_path,
            ("timing/channel_skew_bins",),
        )
        if channel_skew_dataset is None:
            return None, "", f"no channel_skew dataset found under {calibration_path}"

        channel_skew = np.asarray(channel_skew_dataset[...], dtype=float)
        if channel_skew.ndim != 1:
            return (
                None,
                channel_skew_path,
                (
                    f"channel_skew at {channel_skew_path} must be 1D, got {channel_skew.shape}"
                ),
            )

        channel_index_dataset, _ = self._find_child_dataset(
            handle,
            calibration_path,
            ("channels/index",),
        )
        if channel_index_dataset is not None:
            channel_index = np.asarray(channel_index_dataset[...], dtype=int)
        elif channel_skew.shape[0] == source_info["channel_count"]:
            channel_index = np.arange(source_info["channel_count"], dtype=int)
        else:
            return (
                None,
                channel_skew_path,
                (
                    f"channel_skew length {channel_skew.shape[0]} does not match source "
                    f"channel count {source_info['channel_count']} and no channel_index was found"
                ),
            )

        if channel_index.ndim != 1 or channel_index.shape != channel_skew.shape:
            return (
                None,
                channel_skew_path,
                (
                    "channel_index must be 1D with the same length as channel_skew "
                    f"(got {channel_index.shape} and {channel_skew.shape})"
                ),
            )

        skew_by_channel = {
            int(channel): float(skew)
            for channel, skew in zip(channel_index, channel_skew)
        }
        missing_channels = [
            channel for channel in selected_channels if channel not in skew_by_channel
        ]
        if missing_channels:
            return (
                None,
                channel_skew_path,
                (
                    f"channel_skew at {channel_skew_path} is missing source channels {missing_channels}"
                ),
            )

        selected_skew = np.asarray(
            [skew_by_channel[int(channel)] for channel in selected_channels],
            dtype=float,
        )
        return selected_skew, channel_skew_path, ""

    def _selected_aligned_trace(
        self,
        handle: h5py.File,
        calibration_path: str,
        trace_name: str,
        selected_channels: Sequence[int],
    ) -> tuple[np.ndarray | None, str, str, str]:
        trace_dataset, trace_path = self._find_child_dataset(
            handle,
            calibration_path,
            (f"aligned/{trace_name}",),
        )
        if trace_dataset is None:
            return (
                None,
                "",
                "",
                f"no aligned/{trace_name} dataset found under {calibration_path}",
            )

        trace = np.asarray(trace_dataset[...], dtype=float)
        if trace.ndim != 2:
            return (
                None,
                trace_path,
                "",
                (f"aligned trace at {trace_path} must be 2D, got {trace.shape}"),
            )

        channel_index_dataset, channel_index_path = self._find_child_dataset(
            handle,
            calibration_path,
            ("channels/index",),
        )
        if channel_index_dataset is None:
            return (
                None,
                trace_path,
                "",
                f"no channels/index dataset found under {calibration_path}",
            )

        channel_index = np.asarray(channel_index_dataset[...], dtype=int)
        if channel_index.ndim != 1 or channel_index.shape != (trace.shape[1],):
            return (
                None,
                trace_path,
                channel_index_path,
                (
                    "channels/index must be 1D with the same length as the "
                    f"aligned trace channel axis (got {channel_index.shape} and {trace.shape})"
                ),
            )

        position_by_channel = {
            int(channel): position for position, channel in enumerate(channel_index)
        }
        missing_channels = [
            channel
            for channel in selected_channels
            if channel not in position_by_channel
        ]
        if missing_channels:
            return (
                None,
                trace_path,
                channel_index_path,
                (
                    f"aligned trace at {trace_path} is missing source channels {missing_channels}"
                ),
            )

        positions = [position_by_channel[int(channel)] for channel in selected_channels]
        return trace[:, positions], trace_path, channel_index_path, ""

    def _resolve_source_infos(
        self, handle: h5py.File
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        primary_dataset = self._find_dataset(
            handle,
            self.primary_data_key,
            DEFAULT_SPAD_DATA_KEYS,
            "SPAD data",
            required=self.create_sum_channels
            or self.create_sum_channels_with_skew_correction,
        )
        extra_dataset = self._find_dataset(
            handle,
            self.extra_data_key,
            DEFAULT_AUX_DATA_KEYS,
            "aux data",
            required=False,
        )

        primary_info = (
            self._source_info(primary_dataset, "spad")
            if primary_dataset is not None
            else None
        )
        extra_info = (
            self._source_info(extra_dataset, "aux")
            if extra_dataset is not None
            else None
        )
        if (
            primary_info is not None
            and extra_info is not None
            and primary_info["shape"][:-1] != extra_info["shape"][:-1]
        ):
            raise ValueError(
                "SPAD and aux data must share all non-channel dimensions "
                f"(got {primary_info['shape']} and {extra_info['shape']})"
            )
        return primary_info, extra_info

    def _resolve_analog_source_info(self, handle: h5py.File) -> dict[str, Any] | None:
        analog_dataset = self._find_dataset(
            handle,
            None,
            DEFAULT_ANALOG_DATA_KEYS,
            "analog data",
            required=False,
        )
        return (
            self._source_info(analog_dataset, "analog")
            if analog_dataset is not None
            else None
        )

    def _timing_attr_source(
        self, handle: h5py.File, primary_info: Mapping[str, Any] | None
    ) -> tuple[str, Any]:
        for metadata_timing_path in (
            "/raw/metadata/acquisition/timing",
            "/metadata/acquisition/timing",
        ):
            if metadata_timing_path.strip("/") in handle:
                return metadata_timing_path, handle[metadata_timing_path].attrs

        calibration_path = self._calibration_path_for_source(handle, primary_info)
        if calibration_path:
            return calibration_path, handle[calibration_path].attrs

        return "", {}

    def _build_metadata_attrs(
        self,
        handle: h5py.File,
        primary_info: Mapping[str, Any],
        channels: Sequence[int],
        metadata: Any,
        fallback_time_axis_run_id: str | None = None,
    ) -> dict[str, Any]:
        source_shape = primary_info["shape"]
        nrep, nz, ny, nx = (int(source_shape[i]) for i in range(4))
        circular_repetition_count = (
            int(source_shape[4]) if len(source_shape) == 8 else 1
        )
        circular_point_count = int(source_shape[5]) if len(source_shape) == 8 else 1
        output_time_bins = int(source_shape[-2])
        source_metadata_path = self._get_existing_path(
            handle,
            (
                "/raw/metadata",
                "/metadata",
                "/calibration/provenance/input_data_metadata",
            ),
        )
        source_axes_path = self._get_existing_path(handle, ("/raw/axes", "/axes"))
        source_time_axis_path = self._get_existing_path(
            handle,
            ("/raw/axes/digital_time_ns", "/axes/digital_time_ns"),
        )
        source_timing_metadata_path, timing_attrs = self._timing_attr_source(
            handle, primary_info
        )

        laser_period_ns = self._safe_float(timing_attrs.get("laser_period_ns", np.nan))
        if not np.isfinite(laser_period_ns):
            laser_period_ns = self._safe_float(getattr(self, "period_ns", np.nan))

        laser_frequency_mhz = self._safe_float(
            timing_attrs.get("laser_frequency_mhz", np.nan)
        )
        if not np.isfinite(laser_frequency_mhz):
            if np.isfinite(laser_period_ns) and laser_period_ns > 0:
                laser_frequency_mhz = 1000.0 / laser_period_ns
            else:
                laser_frequency_mhz = self._safe_float(
                    self._metadata_get(metadata, "dfd_frequency", np.nan)
                )

        if (
            not np.isfinite(laser_period_ns)
            and np.isfinite(laser_frequency_mhz)
            and laser_frequency_mhz > 0
        ):
            laser_period_ns = 1000.0 / laser_frequency_mhz

        time_bin_ns = self._safe_float(
            timing_attrs.get(
                "time_bin_ns",
                timing_attrs.get(
                    "digital_time_bin_ns",
                    timing_attrs.get(
                        "timebin_in_ns", timing_attrs.get("digital_timebin_ns", np.nan)
                    ),
                ),
            )
        )

        dfd_active = bool(
            timing_attrs.get(
                "dfd_active",
                self._metadata_get(
                    metadata,
                    "dfd_active",
                    self._metadata_get(metadata, "dfd_activate", False),
                ),
            )
        )
        acquisition_mode = str(
            timing_attrs.get("acquisition_mode", "dfd" if dfd_active else "normal")
        )
        timing_reference = str(
            timing_attrs.get(
                "timing_reference",
                "laser_period" if acquisition_mode == "dfd" else "pixel_dwell",
            )
        )

        range_x_um = self._safe_float(self._metadata_get(metadata, "rangex", np.nan))
        range_y_um = self._safe_float(self._metadata_get(metadata, "rangey", np.nan))
        range_z_um = self._safe_float(self._metadata_get(metadata, "rangez", np.nan))
        offset_x_um = self._calibrated_offset_um(metadata, "x")
        offset_y_um = self._calibrated_offset_um(metadata, "y")
        offset_z_um = self._calibrated_offset_um(metadata, "z")

        pixel_size_x_um = self._safe_float(
            self._metadata_get(metadata, "pixel_size_x_um", np.nan),
            self._pixel_spacing_from_range(range_x_um, nx),
        )
        pixel_size_y_um = self._safe_float(
            self._metadata_get(metadata, "pixel_size_y_um", np.nan),
            self._pixel_spacing_from_range(range_y_um, ny),
        )
        pixel_size_z_um = self._safe_float(
            self._metadata_get(metadata, "pixel_size_z_um", np.nan),
            self._pixel_spacing_from_range(range_z_um, nz),
        )

        pixel_dwell_time_us = self._safe_float(
            timing_attrs.get("pixel_dwell_time_us", np.nan)
        )
        if not np.isfinite(pixel_dwell_time_us):
            dt_us = self._safe_float(self._metadata_get(metadata, "dt", np.nan))
            nbin = self._safe_float(self._metadata_get(metadata, "nbin", np.nan))
            if np.isfinite(dt_us) and np.isfinite(nbin):
                pixel_dwell_time_us = dt_us * nbin
        if not np.isfinite(time_bin_ns) and np.isfinite(laser_period_ns):
            time_bin_ns = laser_period_ns / output_time_bins
        if not np.isfinite(time_bin_ns) and np.isfinite(pixel_dwell_time_us):
            time_bin_ns = pixel_dwell_time_us * 1000.0 / output_time_bins
        pixel_dwell_time_ns = (
            pixel_dwell_time_us * 1000.0 if np.isfinite(pixel_dwell_time_us) else np.nan
        )
        frame_time_s = (
            pixel_dwell_time_us * nx * ny / 1e6
            if np.isfinite(pixel_dwell_time_us)
            else np.nan
        )
        volume_time_s = frame_time_s * nz if np.isfinite(frame_time_s) else np.nan
        acquisition_duration_s = (
            volume_time_s * nrep if np.isfinite(volume_time_s) else np.nan
        )

        if not source_time_axis_path:
            if fallback_time_axis_run_id is None:
                fallback_time_axis_run_id = self.sum_channels_run_id
            source_time_axis_path = self._time_axis_path(fallback_time_axis_run_id)

        return {
            "source_metadata_path": source_metadata_path,
            "source_timing_metadata_path": source_timing_metadata_path,
            "source_axes_path": source_axes_path,
            "source_time_axis_path": source_time_axis_path,
            "acquisition_mode": acquisition_mode,
            "timing_reference": timing_reference,
            "data_layout": primary_info["data_layout"],
            "subpixel_scan_mode": primary_info["subpixel_scan_mode"],
            "nrep": nrep,
            "nz": nz,
            "ny": ny,
            "nx": nx,
            "circular_repetition_count": circular_repetition_count,
            "circular_point_count": circular_point_count,
            "output_nrep": nrep,
            "output_nz": nz,
            "output_ny": ny,
            "output_nx": nx,
            "output_circular_repetition_count": circular_repetition_count,
            "output_circular_point_count": circular_point_count,
            "range_x_um": range_x_um,
            "range_y_um": range_y_um,
            "range_z_um": range_z_um,
            "offset_x_um": offset_x_um,
            "offset_y_um": offset_y_um,
            "offset_z_um": offset_z_um,
            "range_to_pixel_spacing_rule": "range_um / (n - 1) for n > 1; 0 for n == 1",
            "pixel_size_x_um": pixel_size_x_um,
            "pixel_size_y_um": pixel_size_y_um,
            "pixel_size_z_um": pixel_size_z_um,
            "output_pixel_size_x_um": pixel_size_x_um,
            "output_pixel_size_y_um": pixel_size_y_um,
            "output_pixel_size_z_um": pixel_size_z_um,
            "time_bins": output_time_bins,
            "output_time_bins": output_time_bins,
            "selected_time_bins_json": json.dumps(list(range(output_time_bins))),
            "time_bin_ns": time_bin_ns,
            "time_axis_start_ns": 0.0,
            "time_axis_last_ns": time_bin_ns * max(output_time_bins - 1, 0)
            if np.isfinite(time_bin_ns)
            else np.nan,
            "time_axis_span_ns": time_bin_ns * output_time_bins
            if np.isfinite(time_bin_ns)
            else np.nan,
            "laser_frequency_mhz": laser_frequency_mhz,
            "laser_period_ns": laser_period_ns,
            "dwell_time_per_circular_point_us": self._safe_float(
                timing_attrs.get("dwell_time_per_circular_point_us", np.nan)
            ),
            "pixel_dwell_time_us": pixel_dwell_time_us,
            "pixel_dwell_time_ns": pixel_dwell_time_ns,
            "frame_time_s": frame_time_s,
            "volume_time_s": volume_time_s,
            "acquisition_duration_s": acquisition_duration_s,
            "spad_channel_count": primary_info["channel_count"],
            "selected_channel_count": len(channels),
            "selected_channels_json": json.dumps(channels),
            "channel_aggregation": SUM_CHANNELS_AGGREGATION,
            "use_calibration": bool(
                source_timing_metadata_path.startswith("/calibration")
            ),
            "calibration_result_path": source_timing_metadata_path
            if source_timing_metadata_path.startswith("/calibration")
            else "",
            "metadata_warnings_json": "[]",
        }

    def _create_axis_dataset(
        self,
        axes_group: h5py.Group,
        name: str,
        data: ArrayLike,
        units: str,
        long_name: str,
        axis: str,
    ) -> h5py.Dataset:
        dataset = axes_group.create_dataset(
            name, data=np.asarray(data, dtype=np.float64)
        )
        self._set_attrs(
            dataset,
            {
                "units": units,
                "long_name": long_name,
                "axis": axis,
            },
        )
        return dataset

    def _create_axes(
        self, run_group: h5py.Group, metadata_attrs: Mapping[str, Any]
    ) -> h5py.Group:
        axes_group = run_group.create_group("axes")
        nrep = int(metadata_attrs["output_nrep"])
        nz = int(metadata_attrs["output_nz"])
        ny = int(metadata_attrs["output_ny"])
        nx = int(metadata_attrs["output_nx"])
        circular_repetition_count = int(
            metadata_attrs.get("output_circular_repetition_count", 1)
        )
        circular_point_count = int(metadata_attrs.get("output_circular_point_count", 1))
        output_time_bins = int(metadata_attrs["output_time_bins"])

        self._create_axis_dataset(
            axes_group,
            "repetition_index",
            np.arange(nrep, dtype=np.float64),
            "index",
            "repetition index",
            "repetition",
        )

        for name, count, range_key, offset_key, pixel_key, axis in (
            ("z_um", nz, "range_z_um", "offset_z_um", "output_pixel_size_z_um", "z"),
            ("y_um", ny, "range_y_um", "offset_y_um", "output_pixel_size_y_um", "y"),
            ("x_um", nx, "range_x_um", "offset_x_um", "output_pixel_size_x_um", "x"),
        ):
            values, units = self._spatial_axis_values(
                count,
                metadata_attrs[range_key],
                metadata_attrs[offset_key],
            )
            dataset = self._create_axis_dataset(
                axes_group,
                name,
                values,
                units,
                f"{axis} position",
                axis,
            )
            self._set_attrs(
                dataset,
                {
                    "range_um": metadata_attrs[range_key],
                    "offset_um": metadata_attrs[offset_key],
                    "pixel_size_um": metadata_attrs[pixel_key],
                    "coordinate_rule": "linspace(offset_um - range_um/2, offset_um + range_um/2, n)",
                },
            )

        if metadata_attrs.get("data_layout") == "circular_8d":
            self._create_axis_dataset(
                axes_group,
                "circular_repetition_index",
                np.arange(circular_repetition_count, dtype=np.float64),
                "index",
                "circular repetition index",
                "circular_repetition",
            )
            self._create_axis_dataset(
                axes_group,
                "circular_point_index",
                np.arange(circular_point_count, dtype=np.float64),
                "index",
                "circular point index",
                "circular_point",
            )

        time_values, time_units = self._time_axis(
            output_time_bins, metadata_attrs["time_bin_ns"]
        )
        self._create_axis_dataset(
            axes_group, "time_ns", time_values, time_units, "time", "time_bin"
        )
        return axes_group

    def _create_virtual_channel_dataset(
        self, group: h5py.Group, source_info: Mapping[str, Any], channel_index: int
    ) -> None:
        source_dataset = source_info["dataset"]
        name = f"channel_{int(channel_index)}"
        layout = h5py.VirtualLayout(
            shape=source_dataset.shape[:-1], dtype=source_dataset.dtype
        )
        source = h5py.VirtualSource(
            ".",
            source_dataset.name,
            shape=source_dataset.shape,
            dtype=source_dataset.dtype,
        )
        source_selection = (slice(None),) * (source_dataset.ndim - 1) + (
            int(channel_index),
        )
        layout[(slice(None),) * (source_dataset.ndim - 1)] = source[source_selection]
        dataset = group.create_virtual_dataset(name, layout, fillvalue=0)
        self._set_attrs(
            dataset,
            {
                "virtual_channel_name": name,
                "virtual_channel_type": source_info["kind"],
                "virtual_source_file": ".",
                "source_data_path": source_info["path"],
                "source_channel_index": int(channel_index),
                "source_channel_axis": -1,
                "source_channel_axis_path": source_info["channel_axis_path"],
                "source_selection": self._source_selection_string(
                    source_dataset.ndim, channel_index
                ),
                "axis_order": source_info["output_axis_order"],
                "units": source_info["units"],
                "is_virtual_dataset": True,
            },
        )

    def _create_virtual_channel_group(
        self, parent_group: h5py.Group, source_info: Mapping[str, Any]
    ) -> None:
        group = parent_group.create_group(source_info["kind"])
        self._set_attrs(
            group,
            {
                "description": (
                    f"Virtual datasets mapping individual {source_info['kind']} "
                    "source channels."
                ),
                "virtual_channel_type": source_info["kind"],
                "source_data_path": source_info["path"],
                "source_channel_axis": -1,
                "source_channel_axis_path": source_info["channel_axis_path"],
                "channel_count": source_info["channel_count"],
                "source_axis_order": source_info["source_axis_order"],
                "virtual_axis_order": source_info["output_axis_order"],
                "data_layout": source_info["data_layout"],
                "units": source_info["units"],
                "naming_rule": "channel_<channel_index>",
            },
        )
        for channel_index in range(source_info["channel_count"]):
            self._create_virtual_channel_dataset(group, source_info, channel_index)

    def _create_virtual_channels(
        self,
        output_group: h5py.Group,
        primary_info: Mapping[str, Any] | None,
        extra_info: Mapping[str, Any] | None,
        analog_info: Mapping[str, Any] | None = None,
    ) -> None:
        group = output_group.create_group("virtual_channels")
        source_infos = [
            source_info
            for source_info in (primary_info, extra_info, analog_info)
            if source_info is not None
        ]
        axis_source_info = source_infos[0] if source_infos else None
        self._set_attrs(
            group,
            {
                "description": (
                    "Typed virtual datasets mapping individual source channels."
                ),
                "spad_source_data_path": primary_info["path"]
                if primary_info is not None
                else "",
                "aux_source_data_path": extra_info["path"]
                if extra_info is not None
                else "",
                "analog_source_data_path": analog_info["path"]
                if analog_info is not None
                else "",
                "spad_channel_count": primary_info["channel_count"]
                if primary_info is not None
                else 0,
                "aux_channel_count": extra_info["channel_count"]
                if extra_info is not None
                else 0,
                "analog_channel_count": analog_info["channel_count"]
                if analog_info is not None
                else 0,
                "source_axis_order": axis_source_info["source_axis_order"]
                if axis_source_info is not None
                else "",
                "virtual_axis_order": axis_source_info["output_axis_order"]
                if axis_source_info is not None
                else "",
                "naming_rule": "<kind>/channel_<channel_index>",
                "kind_groups_json": json.dumps(
                    [source_info["kind"] for source_info in source_infos]
                ),
            },
        )
        for source_info in source_infos:
            self._create_virtual_channel_group(group, source_info)

    def _sum_channels_to_dataset(
        self,
        source_dataset: h5py.Dataset,
        target_dataset: h5py.Dataset,
        channels: Sequence[int],
    ) -> None:
        channel_count = int(source_dataset.shape[-1])
        channel_indexer = self._channel_indexer(channels, channel_count)
        output_shape = source_dataset.shape[:-1]
        y_size = int(source_dataset.shape[2])
        x_size = int(source_dataset.shape[3])
        suffix_shape = tuple(int(size) for size in source_dataset.shape[4:-1])
        suffix_size = int(np.prod(suffix_shape, dtype=np.int64)) if suffix_shape else 1
        bytes_per_y = max(
            1,
            x_size
            * suffix_size
            * len(channels)
            * max(
                np.dtype(source_dataset.dtype).itemsize,
                np.dtype(target_dataset.dtype).itemsize,
            ),
        )
        y_chunk = max(1, min(y_size, self.max_block_bytes // bytes_per_y))
        prefix_shape = tuple(int(size) for size in source_dataset.shape[:2])
        suffix_slices = (slice(None),) * len(suffix_shape)

        for prefix in np.ndindex(prefix_shape):
            for y0 in range(0, y_size, y_chunk):
                y1 = min(y0 + y_chunk, y_size)
                source_selection = (
                    prefix
                    + (slice(y0, y1), slice(None))
                    + suffix_slices
                    + (channel_indexer,)
                )
                target_selection = prefix + (slice(y0, y1), slice(None)) + suffix_slices
                block = source_dataset[source_selection]
                summed = np.sum(block, axis=-1, dtype=target_dataset.dtype)
                expected_shape = (
                    output_shape[:2] + (y1 - y0, output_shape[3]) + output_shape[4:]
                )
                if summed.shape != expected_shape[2:]:
                    summed = np.reshape(summed, expected_shape[2:])
                target_dataset[target_selection] = summed

    def _sum_channels_with_shifts_to_dataset(
        self,
        source_dataset: h5py.Dataset,
        target_dataset: h5py.Dataset,
        channels: Sequence[int],
        shifts: ArrayLike,
    ) -> None:
        channel_count = int(source_dataset.shape[-1])
        channel_indexer = self._channel_indexer(channels, channel_count)
        shifts = np.asarray(shifts, dtype=float)
        if shifts.shape != (len(channels),):
            raise ValueError(
                f"shifts must have shape ({len(channels)},), got {shifts.shape}"
            )

        output_shape = source_dataset.shape[:-1]
        y_size = int(source_dataset.shape[2])
        x_size = int(source_dataset.shape[3])
        suffix_shape = tuple(int(size) for size in source_dataset.shape[4:-1])
        suffix_size = int(np.prod(suffix_shape, dtype=np.int64)) if suffix_shape else 1
        bytes_per_y = max(
            1,
            x_size
            * suffix_size
            * len(channels)
            * max(
                np.dtype(source_dataset.dtype).itemsize,
                np.dtype(target_dataset.dtype).itemsize,
            ),
        )
        y_chunk = max(1, min(y_size, self.max_block_bytes // bytes_per_y))
        prefix_shape = tuple(int(size) for size in source_dataset.shape[:2])
        suffix_slices = (slice(None),) * len(suffix_shape)

        for prefix in np.ndindex(prefix_shape):
            for y0 in range(0, y_size, y_chunk):
                y1 = min(y0 + y_chunk, y_size)
                source_selection = (
                    prefix
                    + (slice(y0, y1), slice(None))
                    + suffix_slices
                    + (channel_indexer,)
                )
                target_selection = prefix + (slice(y0, y1), slice(None)) + suffix_slices
                block = source_dataset[source_selection]
                shifted_sum = sum_shifted_channels(
                    block,
                    shifts,
                    axis=(),
                    reverse_shifts=self.shifted_sum_reverse_shifts,
                    device=self.shifted_sum_backend,
                    chunk_size=self.shifted_sum_chunk_size,
                    show_progress=self.shifted_sum_show_progress,
                )
                expected_shape = (
                    output_shape[:2] + (y1 - y0, output_shape[3]) + output_shape[4:]
                )
                if shifted_sum.shape != expected_shape[2:]:
                    shifted_sum = np.reshape(shifted_sum, expected_shape[2:])
                target_dataset[target_selection] = shifted_sum

    def _create_sum_channels_product(
        self,
        products_group: h5py.Group,
        name: str,
        source_info: Mapping[str, Any],
        channels: Sequence[int],
        metadata_attrs: Mapping[str, Any],
        source_calibration_path: str,
        long_name: str,
        description: str,
    ) -> h5py.Dataset:
        source_dataset = source_info["dataset"]
        dtype = self._default_sum_dtype(source_dataset.dtype, len(channels))
        kwargs = {
            "shape": source_dataset.shape[:-1],
            "dtype": dtype,
            "chunks": True,
        }
        if self.compression:
            kwargs["compression"] = self.compression
        dataset = products_group.create_dataset(name, **kwargs)
        self._set_attrs(
            dataset,
            {
                "units": "counts",
                "long_name": long_name,
                "axis_order": source_info["output_axis_order"],
                "source_data_path": source_info["path"],
                "source_calibration_path": source_calibration_path,
                "source_metadata_path": metadata_attrs["source_metadata_path"],
                "metadata_path": self._metadata_path(self.sum_channels_run_id),
                "time_axis_path": self._time_axis_path(self.sum_channels_run_id),
                "time_bin_ns": metadata_attrs["time_bin_ns"],
                "laser_frequency_mhz": metadata_attrs["laser_frequency_mhz"],
                "laser_period_ns": metadata_attrs["laser_period_ns"],
                "source_channel_axis": -1,
                "selected_channels_json": json.dumps(channels),
                "channel_aggregation": SUM_CHANNELS_AGGREGATION,
                "description": description,
            },
        )
        self._sum_channels_to_dataset(source_dataset, dataset, channels)
        return dataset

    def _create_sum_channels_with_skew_correction_product(
        self,
        products_group: h5py.Group,
        name: str,
        source_info: Mapping[str, Any],
        channels: Sequence[int],
        shifts: ArrayLike,
        channel_skew_path: str,
        metadata_attrs: Mapping[str, Any],
        source_calibration_path: str,
        long_name: str,
        description: str,
    ) -> h5py.Dataset:
        source_dataset = source_info["dataset"]
        kwargs = {
            "shape": source_dataset.shape[:-1],
            "dtype": np.dtype("float64"),
            "chunks": True,
        }
        if self.compression:
            kwargs["compression"] = self.compression
        dataset = products_group.create_dataset(name, **kwargs)
        self._set_attrs(
            dataset,
            {
                "units": "counts",
                "long_name": long_name,
                "axis_order": source_info["output_axis_order"],
                "source_data_path": source_info["path"],
                "source_calibration_path": source_calibration_path,
                "source_metadata_path": metadata_attrs["source_metadata_path"],
                "metadata_path": self._metadata_path(
                    self.sum_channels_with_skew_correction_run_id
                ),
                "time_axis_path": self._time_axis_path(
                    self.sum_channels_with_skew_correction_run_id
                ),
                "time_bin_ns": metadata_attrs["time_bin_ns"],
                "laser_frequency_mhz": metadata_attrs["laser_frequency_mhz"],
                "laser_period_ns": metadata_attrs["laser_period_ns"],
                "source_channel_axis": -1,
                "selected_channels_json": json.dumps(channels),
                "channel_aggregation": SUM_CHANNELS_WITH_SKEW_CORRECTION_AGGREGATION,
                "channel_skew_path": channel_skew_path,
                "channel_skew_json": json.dumps(
                    np.asarray(shifts, dtype=float).tolist()
                ),
                "reverse_shifts": self.shifted_sum_reverse_shifts,
                "shift_backend": self.shifted_sum_backend,
                "description": description,
            },
        )
        self._sum_channels_with_shifts_to_dataset(
            source_dataset, dataset, channels, shifts
        )
        return dataset

    def _create_common_shifted_calibration_trace(
        self,
        output_group: h5py.Group,
        handle: h5py.File,
        output_id: str,
        trace_kind: str,
        calibration_path: str,
        trace_name: str,
        channels: Sequence[int],
        shifts: ArrayLike,
        channel_skew_path: str,
        metadata_attrs: Mapping[str, Any],
        long_name: str,
        description: str,
    ) -> h5py.Dataset | None:
        trace, trace_path, channel_index_path, error = self._selected_aligned_trace(
            handle,
            calibration_path,
            trace_name,
            channels,
        )
        if error:
            output_group.attrs[f"{output_id}_skipped"] = True
            output_group.attrs[f"{output_id}_skip_reason"] = error
            return None

        # _selected_aligned_trace returns a trace whenever it returns no error
        shifted_sum = sum_shifted_channels(
            cast("np.ndarray", trace),
            shifts,
            axis=(),
            reverse_shifts=self.shifted_sum_reverse_shifts,
            device=self.shifted_sum_backend,
            chunk_size=self.shifted_sum_chunk_size,
            show_progress=self.shifted_sum_show_progress,
        )
        if output_id in output_group:
            del output_group[output_id]
        run_group = output_group.create_group(output_id)
        trace_product_path = self._product_path(output_id, "trace")
        trace_metadata_path = self._metadata_path(output_id)
        trace_time_axis_path = self._time_axis_path(output_id)
        self._set_attrs(
            run_group,
            {
                "output_id": output_id,
                "output_type": "trace_tool",
                "trace_kind": trace_kind,
                "tool_name": long_name,
                "created_utc": self._utc_now(),
                "software_name": "brighteyes",
                "software_version": self._package_version(),
                "algorithm_name": "sum_channel_applying_shifts",
                "algorithm_version": "0.1.0",
                "source_output_run_id": self.sum_channels_with_skew_correction_run_id,
                "source_output_run_path": self._run_path(
                    self.sum_channels_with_skew_correction_run_id
                ),
                "source_trace_path": trace_path,
                "source_calibration_path": calibration_path,
                "source_channel_index_path": channel_index_path,
                "source_metadata_path": metadata_attrs["source_metadata_path"],
                "source_time_axis_path": metadata_attrs["source_time_axis_path"],
                "output_data_path": trace_product_path,
                "metadata_path": trace_metadata_path,
                "time_axis_path": trace_time_axis_path,
                "channel_skew_path": channel_skew_path,
                "parameter_encoding": "attrs_and_json",
            },
        )

        inputs_group = run_group.create_group("inputs")
        self._set_attrs(
            inputs_group,
            {
                "source_trace_path": trace_path,
                "source_calibration_path": calibration_path,
                "source_channel_index_path": channel_index_path,
                "source_output_run_path": self._run_path(
                    self.sum_channels_with_skew_correction_run_id
                ),
                "selected_channels_json": json.dumps(channels),
                "channel_skew_path": channel_skew_path,
                "channel_skew_json": json.dumps(
                    np.asarray(shifts, dtype=float).tolist()
                ),
            },
        )

        metadata_group = run_group.create_group("metadata")
        self._set_attrs(metadata_group, metadata_attrs)

        parameters_group = run_group.create_group("parameters")
        self._set_attrs(
            parameters_group,
            {
                "parameters_json": json.dumps(
                    {
                        "channels": channels,
                        "reverse_shifts": self.shifted_sum_reverse_shifts,
                        "backend": self.shifted_sum_backend,
                        "chunk_size": self.shifted_sum_chunk_size,
                    }
                ),
                "tool_name": long_name,
                "tool_mode": trace_kind,
                "channel_selection_json": json.dumps(channels),
                "time_bin_selection_json": metadata_attrs["selected_time_bins_json"],
                "normalize_output": False,
                "use_calibration": True,
                "channel_skew_path": channel_skew_path,
                "reverse_shifts": self.shifted_sum_reverse_shifts,
                "backend": self.shifted_sum_backend,
            },
        )

        self._create_axes(run_group, metadata_attrs)
        products_group = run_group.create_group("products")
        dataset = products_group.create_dataset(
            "trace",
            data=np.asarray(shifted_sum, dtype=np.float64),
        )
        self._set_attrs(
            dataset,
            {
                "output_id": output_id,
                "output_run_path": run_group.name,
                "output_type": "trace",
                "trace_kind": trace_kind,
                "units": "normalized_counts",
                "long_name": long_name,
                "axis_order": "time_bin",
                "source_output_run_id": self.sum_channels_with_skew_correction_run_id,
                "source_output_run_path": self._run_path(
                    self.sum_channels_with_skew_correction_run_id
                ),
                "source_trace_path": trace_path,
                "source_calibration_path": calibration_path,
                "source_channel_index_path": channel_index_path,
                "source_metadata_path": metadata_attrs["source_metadata_path"],
                "metadata_path": trace_metadata_path,
                "source_time_axis_path": metadata_attrs["source_time_axis_path"],
                "time_axis_path": trace_time_axis_path,
                "time_bin_ns": metadata_attrs["time_bin_ns"],
                "laser_frequency_mhz": metadata_attrs["laser_frequency_mhz"],
                "laser_period_ns": metadata_attrs["laser_period_ns"],
                "source_channel_axis": -1,
                "selected_channels_json": json.dumps(channels),
                "channel_aggregation": SUM_CHANNELS_WITH_SKEW_CORRECTION_AGGREGATION,
                "channel_skew_path": channel_skew_path,
                "channel_skew_json": json.dumps(
                    np.asarray(shifts, dtype=float).tolist()
                ),
                "algorithm_name": "sum_channel_applying_shifts",
                "algorithm_version": "0.1.0",
                "reverse_shifts": self.shifted_sum_reverse_shifts,
                "shift_backend": self.shifted_sum_backend,
                "description": description,
            },
        )
        self._create_common_run_groups(run_group)
        self._register_trace_output(output_group, trace_kind, output_id, dataset.name)
        return dataset

    def _create_sum_channels_run(
        self,
        handle: h5py.File,
        output_group: h5py.Group,
        primary_info: Mapping[str, Any],
        extra_info: Mapping[str, Any] | None,
    ) -> None:
        metadata = self._read_mcs_metadata(self.data_path)
        channels = self._resolve_channels(
            self.channels, primary_info["channel_count"], "channels"
        )
        metadata_attrs = self._build_metadata_attrs(
            handle,
            primary_info,
            channels,
            metadata,
            fallback_time_axis_run_id=self.sum_channels_run_id,
        )
        extra_channels = None
        if extra_info is not None:
            extra_channels = self._resolve_channels(
                self.extra_channels,
                extra_info["channel_count"],
                "aux_channels",
            )
        primary_calibration_path = self._calibration_path_for_source(
            handle, primary_info
        )
        extra_calibration_path = self._calibration_path_for_source(handle, extra_info)

        run_group = output_group.create_group(self.sum_channels_run_id)
        source_aux_data_path = extra_info["path"] if extra_info is not None else ""
        self._set_attrs(
            run_group,
            {
                "output_id": self.sum_channels_run_id,
                "output_type": "image_tool",
                "tool_name": SUM_CHANNELS_TOOL_NAME,
                "created_utc": self._utc_now(),
                "software_name": "brighteyes",
                "software_version": self._package_version(),
                "algorithm_name": "sum_along_channel_axis",
                "algorithm_version": "0.1.0",
                "source_data_path": primary_info["path"],
                "source_aux_data_path": source_aux_data_path,
                "source_calibration_path": primary_calibration_path,
                "source_aux_calibration_path": extra_calibration_path,
                "source_metadata_path": metadata_attrs["source_metadata_path"],
                "source_timing_metadata_path": metadata_attrs[
                    "source_timing_metadata_path"
                ],
                "source_axes_path": metadata_attrs["source_axes_path"],
                "input_axis_order": primary_info["source_axis_order"],
                "output_axis_order": primary_info["output_axis_order"],
                "output_data_path": self._product_path(
                    self.sum_channels_run_id, "spad"
                ),
                "time_axis_source": metadata_attrs["source_time_axis_path"],
                "time_axis_path": self._time_axis_path(self.sum_channels_run_id),
                "channel_axis_source": f"{primary_info['path']} final axis",
                "parameter_encoding": "attrs_and_json",
            },
        )

        inputs_group = run_group.create_group("inputs")
        self._set_attrs(
            inputs_group,
            {
                "source_data_path": primary_info["path"],
                "source_aux_data_path": source_aux_data_path,
                "source_calibration_path": primary_calibration_path,
                "source_aux_calibration_path": extra_calibration_path,
                "source_paths_json": json.dumps(
                    [
                        path
                        for path in (primary_info["path"], source_aux_data_path)
                        if path
                    ]
                ),
                "input_axis_order": primary_info["source_axis_order"],
                "selected_channels_json": json.dumps(channels),
                "selected_aux_channels_json": json.dumps(extra_channels or []),
                "selected_time_bins_json": metadata_attrs["selected_time_bins_json"],
                "mask_source_path": "",
            },
        )

        metadata_group = run_group.create_group("metadata")
        self._set_attrs(metadata_group, metadata_attrs)

        parameters_group = run_group.create_group("parameters")
        self._set_attrs(
            parameters_group,
            {
                "parameters_json": json.dumps(
                    {
                        "channels": channels,
                        "aux_channels": extra_channels or [],
                        "include_aux_sum": self.include_extra_sum,
                    }
                ),
                "tool_name": SUM_CHANNELS_TOOL_NAME,
                "tool_mode": "channel_sum",
                "channel_selection_json": json.dumps(channels),
                "time_bin_selection_json": metadata_attrs["selected_time_bins_json"],
                "spatial_binning": "none",
                "normalize_output": False,
                "use_calibration": metadata_attrs["use_calibration"],
            },
        )

        self._create_axes(run_group, metadata_attrs)
        products_group = run_group.create_group("products")
        self._create_sum_channels_product(
            products_group,
            "spad",
            primary_info,
            channels,
            metadata_attrs,
            primary_calibration_path,
            "channel-summed SPAD digital detector counts",
            (
                "SPAD sum_channels_without_corrections output produced by summing "
                "selected detector channels."
            ),
        )

        if self.include_extra_sum and extra_info is not None:
            self._create_sum_channels_product(
                products_group,
                "aux",
                extra_info,
                # extra_channels is always resolved when extra_info is not None
                cast("list[int]", extra_channels),
                metadata_attrs,
                extra_calibration_path,
                "channel-summed auxiliary digital FIFO counts",
                (
                    "Auxiliary sum_channels_without_corrections output produced by "
                    "summing selected aux digital channels."
                ),
            )

        self._create_common_run_groups(run_group)

    def _create_sum_channels_with_skew_correction_run(
        self,
        handle: h5py.File,
        output_group: h5py.Group,
        primary_info: Mapping[str, Any],
        extra_info: Mapping[str, Any] | None,
    ) -> bool:
        metadata = self._read_mcs_metadata(self.data_path)
        channels = self._resolve_channels(
            self.channels, primary_info["channel_count"], "channels"
        )
        primary_shifts, primary_skew_path, primary_skew_error = (
            self._resolve_channel_skew(
                handle,
                primary_info,
                channels,
            )
        )
        if primary_shifts is None:
            message = (
                f"{SUM_CHANNELS_WITH_SKEW_CORRECTION_AGGREGATION} skipped: "
                f"{primary_skew_error}"
            )
            if self.require_shifted_sum:
                raise ValueError(message)
            output_group.attrs["sum_channels_with_skew_correction_skipped"] = True
            output_group.attrs["sum_channels_with_skew_correction_skip_reason"] = (
                message
            )
            return False

        metadata_attrs = self._build_metadata_attrs(
            handle,
            primary_info,
            channels,
            metadata,
            fallback_time_axis_run_id=self.sum_channels_with_skew_correction_run_id,
        )
        metadata_attrs["channel_aggregation"] = (
            SUM_CHANNELS_WITH_SKEW_CORRECTION_AGGREGATION
        )

        extra_channels = None
        extra_shifts = None
        extra_skew_path = ""
        extra_skew_error = ""
        if extra_info is not None:
            extra_channels = self._resolve_channels(
                self.extra_channels,
                extra_info["channel_count"],
                "aux_channels",
            )
            extra_shifts, extra_skew_path, extra_skew_error = (
                self._resolve_channel_skew(
                    handle,
                    extra_info,
                    extra_channels,
                )
            )

        primary_calibration_path = self._calibration_path_for_source(
            handle, primary_info
        )
        extra_calibration_path = self._calibration_path_for_source(handle, extra_info)
        source_aux_data_path = extra_info["path"] if extra_info is not None else ""

        run_group = output_group.create_group(
            self.sum_channels_with_skew_correction_run_id
        )
        self._set_attrs(
            run_group,
            {
                "output_id": self.sum_channels_with_skew_correction_run_id,
                "output_type": "image_tool",
                "tool_name": SUM_CHANNELS_WITH_SKEW_CORRECTION_TOOL_NAME,
                "created_utc": self._utc_now(),
                "software_name": "brighteyes",
                "software_version": self._package_version(),
                "algorithm_name": "sum_channel_applying_shifts",
                "algorithm_version": "0.1.0",
                "source_data_path": primary_info["path"],
                "source_aux_data_path": source_aux_data_path,
                "source_calibration_path": primary_calibration_path,
                "source_aux_calibration_path": extra_calibration_path,
                "source_metadata_path": metadata_attrs["source_metadata_path"],
                "source_timing_metadata_path": metadata_attrs[
                    "source_timing_metadata_path"
                ],
                "source_axes_path": metadata_attrs["source_axes_path"],
                "input_axis_order": primary_info["source_axis_order"],
                "output_axis_order": primary_info["output_axis_order"],
                "output_data_path": self._product_path(
                    self.sum_channels_with_skew_correction_run_id,
                    "spad",
                ),
                "time_axis_source": metadata_attrs["source_time_axis_path"],
                "time_axis_path": self._time_axis_path(
                    self.sum_channels_with_skew_correction_run_id
                ),
                "channel_axis_source": f"{primary_info['path']} final axis",
                "channel_skew_path": primary_skew_path,
                "parameter_encoding": "attrs_and_json",
            },
        )

        inputs_group = run_group.create_group("inputs")
        self._set_attrs(
            inputs_group,
            {
                "source_data_path": primary_info["path"],
                "source_aux_data_path": source_aux_data_path,
                "source_calibration_path": primary_calibration_path,
                "source_aux_calibration_path": extra_calibration_path,
                "source_paths_json": json.dumps(
                    [
                        path
                        for path in (primary_info["path"], source_aux_data_path)
                        if path
                    ]
                ),
                "input_axis_order": primary_info["source_axis_order"],
                "selected_channels_json": json.dumps(channels),
                "selected_aux_channels_json": json.dumps(extra_channels or []),
                "selected_time_bins_json": metadata_attrs["selected_time_bins_json"],
                "channel_skew_path": primary_skew_path,
                "aux_channel_skew_path": extra_skew_path,
                "mask_source_path": "",
            },
        )

        metadata_group = run_group.create_group("metadata")
        self._set_attrs(metadata_group, metadata_attrs)

        parameters_group = run_group.create_group("parameters")
        self._set_attrs(
            parameters_group,
            {
                "parameters_json": json.dumps(
                    {
                        "channels": channels,
                        "aux_channels": extra_channels or [],
                        "include_aux_shifted_sum": self.include_extra_shifted_sum,
                        "reverse_shifts": self.shifted_sum_reverse_shifts,
                        "backend": self.shifted_sum_backend,
                        "chunk_size": self.shifted_sum_chunk_size,
                    }
                ),
                "tool_name": SUM_CHANNELS_WITH_SKEW_CORRECTION_TOOL_NAME,
                "tool_mode": "channel_sum_with_skew_correction",
                "channel_selection_json": json.dumps(channels),
                "time_bin_selection_json": metadata_attrs["selected_time_bins_json"],
                "spatial_binning": "none",
                "normalize_output": False,
                "use_calibration": True,
                "channel_skew_path": primary_skew_path,
                "reverse_shifts": self.shifted_sum_reverse_shifts,
                "backend": self.shifted_sum_backend,
            },
        )

        self._create_axes(run_group, metadata_attrs)
        products_group = run_group.create_group("products")
        self._create_sum_channels_with_skew_correction_product(
            products_group,
            "spad",
            primary_info,
            channels,
            primary_shifts,
            primary_skew_path,
            metadata_attrs,
            primary_calibration_path,
            "channel-skew-corrected sum of SPAD digital detector counts",
            (
                "SPAD sum_channels_with_skew_correction output produced with "
                "Alignment.sum_channel_applying_shifts(data, channel_skew)."
            ),
        )
        self._create_common_shifted_calibration_trace(
            output_group,
            handle,
            DEFAULT_SUM_IRF_TRACE_ID,
            SUM_IRF_TRACE_OUTPUT_KIND,
            primary_calibration_path,
            "irf_trace",
            channels,
            primary_shifts,
            primary_skew_path,
            metadata_attrs,
            "channel-skew-corrected summed IRF trace",
            (
                "Common IRF trace produced from aligned/irf_trace using "
                "Alignment.sum_channel_applying_shifts(trace, channel_skew)."
            ),
        )
        self._create_common_shifted_calibration_trace(
            output_group,
            handle,
            DEFAULT_SUM_REFERENCE_TRACE_ID,
            SUM_REFERENCE_TRACE_OUTPUT_KIND,
            primary_calibration_path,
            "reference_trace",
            channels,
            primary_shifts,
            primary_skew_path,
            metadata_attrs,
            "channel-skew-corrected summed reference trace",
            (
                "Common reference trace produced from aligned/reference_trace "
                "using Alignment.sum_channel_applying_shifts(trace, channel_skew)."
            ),
        )

        if self.include_extra_shifted_sum and extra_info is not None:
            if extra_shifts is not None:
                self._create_sum_channels_with_skew_correction_product(
                    products_group,
                    "aux",
                    extra_info,
                    # extra_channels is always resolved when extra_info is not None
                    cast("list[int]", extra_channels),
                    extra_shifts,
                    extra_skew_path,
                    metadata_attrs,
                    extra_calibration_path,
                    "channel-skew-corrected sum of auxiliary digital FIFO counts",
                    (
                        "Auxiliary sum_channels_with_skew_correction output produced with "
                        "Alignment.sum_channel_applying_shifts(data, channel_skew)."
                    ),
                )
            else:
                run_group.attrs["aux_sum_channels_with_skew_correction_skipped"] = True
                run_group.attrs["aux_sum_channels_with_skew_correction_skip_reason"] = (
                    extra_skew_error
                )

        self._create_common_run_groups(run_group)
        skew_group = run_group.create_group("intermediates/channel_skew")
        skew_group.create_dataset(
            "spad", data=np.asarray(primary_shifts, dtype=np.float64)
        )
        if extra_shifts is not None:
            skew_group.create_dataset(
                "aux", data=np.asarray(extra_shifts, dtype=np.float64)
            )
        return True

    def build(self) -> str:
        """Create or replace the `/output` group and return the output path."""
        output_path = self._prepare_output_file()
        with h5py.File(output_path, "a") as handle:
            root_attrs = {
                "output_path": f"/{self.output_key}",
                "contains_output": True,
            }
            if (
                "raw" in handle
                and isinstance(handle["raw"], h5py.Group)
                and "spad" in handle["raw"]
            ):
                root_attrs.update(
                    {
                        "data_format_version": BRIGHTEYES_H5_DATA_FORMAT_VERSION,
                        "schema_name": BRIGHTEYES_H5_SCHEMA_NAME,
                        "schema_variant": BRIGHTEYES_H5_SCHEMA_VARIANT,
                    }
                )
            self._set_attrs(handle, root_attrs)
            primary_info, extra_info = self._resolve_source_infos(handle)

            if self.output_key in handle:
                if not self.overwrite:
                    raise FileExistsError(
                        f"/{self.output_key} already exists in {output_path}"
                    )
                del handle[self.output_key]
            output_group = ensure_output_group(handle, self.output_key)

            if self.create_virtual_channels:
                analog_info = self._resolve_analog_source_info(handle)
                self._create_virtual_channels(
                    output_group, primary_info, extra_info, analog_info
                )
            default_product_path = ""
            default_run_path = ""
            if self.create_sum_channels:
                self._create_sum_channels_run(
                    handle,
                    output_group,
                    # primary data is required, so found, when a sum run is created
                    cast("dict[str, Any]", primary_info),
                    extra_info,
                )
                default_product_path = self._product_path(
                    self.sum_channels_run_id, "spad"
                )
                default_run_path = self._run_path(self.sum_channels_run_id)
            if self.create_sum_channels_with_skew_correction:
                shifted_created = self._create_sum_channels_with_skew_correction_run(
                    handle,
                    output_group,
                    # primary data is required, so found, when a sum run is created
                    cast("dict[str, Any]", primary_info),
                    extra_info,
                )
                if shifted_created:
                    default_product_path = self._product_path(
                        self.sum_channels_with_skew_correction_run_id,
                        "spad",
                    )
                    default_run_path = self._run_path(
                        self.sum_channels_with_skew_correction_run_id
                    )

            output_group.attrs["default"] = default_product_path
            output_group.attrs["default_run"] = default_run_path

        return str(output_path)


def build_output(
    data_path: str | PathLike[Any],
    output_path: str | PathLike[Any] | None = None,
    **kwargs: Any,
) -> str:
    """
    Build the BrightEyes `/output` group for an HDF5 file.

    When `output_path` is `None`, the input file is updated in place. Pass
    an explicit `output_path` to preserve the input file and write a copied
    output file.

    The keyword arguments are those of
    [`OutputBuilder`][brighteyes.io.OutputBuilder].
    """
    return OutputBuilder(data_path, output_path=output_path, **kwargs).build()
