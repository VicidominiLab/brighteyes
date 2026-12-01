# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/h5_data_calibrator.py at 821248e.
"""HDF5 calibration, output-building, and structure inspection helpers."""

from __future__ import annotations

import json
import warnings
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any, SupportsFloat, SupportsIndex

import h5py
import numpy as np

from ..common import DEFAULT_IRF_ITERATIONS, shift_linear
from ..io import OutputBuilder, fingerprint_hash_attributes, load_legacy_metadata
from ._channel_skew import estimate_channel_skew
from ._fitting import (
    callable_name,
    canonical_fit_type,
    fit_decay,
    normalize_histogram_1d,
    resolve_fit_setup,
)
from ._irf import clean_irf

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence
    from os import PathLike

    from numpy.typing import ArrayLike

DEFAULT_DATA_KEY = ("data", "data_channels_extra")
DEFAULT_REFERENCE_KEY = None
DEFAULT_TAU_REF = None
DEFAULT_REFERENCE_TYPE = "ref"
DEFAULT_FIT_MODE = "model_shift"
DEFAULT_FIT_TYPE = "likelihood"
DEFAULT_C_REF = 1.0
DEFAULT_REGULARIZATION = 0
DEFAULT_CLEAN_IRF = False
DEFAULT_IRF_CORRECTIONS_TYPE = "median"
DEFAULT_CHANNEL_SKEW_TYPE = "phase_cross_correlation"
DEFAULT_CHANNEL_SKEW_SOURCE = "ref"
DEFAULT_CHANNEL_SKEW_FIT_REFERENCE_CHANNEL = 12
DEFAULT_CHANNEL_SKEW_FIT_UPSAMPLING = 10
DEFAULT_CHANNEL_SKEW_FIT_APODIZE = False
DEFAULT_OVERWRITE = True
BRIGHTEYES_H5_DATA_FORMAT_VERSION = "0.0.6"
BRIGHTEYES_H5_SCHEMA_NAME = "brighteyes_mcs_file"
BRIGHTEYES_H5_SCHEMA_VARIANT = "unified_metadata_axes"
BRIGHTEYES_H5_DATA_PATH = "/raw"
BRIGHTEYES_H5_METADATA_PATH = "/raw/metadata"
BRIGHTEYES_H5_AXES_PATH = "/raw/axes"
BRIGHTEYES_H5_LEGACY_PATH = "/raw/legacy"
BRIGHTEYES_H5_CALIBRATION_PATH = "/calibration"
BRIGHTEYES_H5_OUTPUT_PATH = "/output"


class Calibrator:
    """
    Calibrate per-channel FLIM histograms stored in HDF5 files.

    Parameters
    ----------
    data_path : str or path-like
        HDF5 file containing the data to calibrate.
    reference_path : str or path-like
        HDF5 file containing the reference histogram or IRF source.
    data_key : str or iterable of str, default ``("data", "data_channels_extra")``
        Dataset key or keys to calibrate in ``data_path``. When ``None``, the
        class falls back to ``DEFAULT_DATA_KEYS``.
    reference_key : None, str, iterable of str, or dict, default ``None``
        Dataset key selection for the reference file. If ``None``, each data
        key is mapped to itself. A single string is reused for all data keys, an
        iterable can provide one key per data key, and a dict can map each data
        key explicitly.
    reference_type : {"ref", "irf"}, default ``"ref"``
        Type of reference data. Aliases such as ``"reference"`` are normalized
        internally to ``"ref"``.
    tau_ref : float or None, default ``None``
        Reference lifetime in ns. When ``None``, the reference lifetime is
        estimated from the reference data when needed by the chosen fit mode.
    fit_mode : str, default ``"model_shift"``
        Fitting mode forwarded to the alignment routines.
    fit_type : {"likelihood", "curve_fit_circular", "curve_fit"}, default ``"likelihood"``
        Fitting backend forwarded to the alignment routines.
    C_ref : float, default ``1.0``
        Reference amplitude scaling factor.
    output_path : str or path-like or None, default ``None``
        Output HDF5 path. When ``None``, a default calibrated output path is
        derived from ``data_path``.
    overwrite : bool, default ``True``
        If ``True``, overwrite an existing output file.
    channels : iterable of int or None, default ``None``
        Optional subset of channel indices to calibrate. When ``None``, all
        available channels are processed.
    calibration_key : str, default ``"calibration"``
        Group name used to store calibration outputs in the destination file.
    period_ns : float or None, default ``None``
        Laser period in ns. When ``None``, the value is inferred from metadata
        when possible.
    initial_tau : float or None, default ``None``
        Optional initial guess for the lifetime fit.
    initial_dT : float or None, default ``None``
        Optional initial guess for the temporal shift fit.
    initial_C : float or None, default ``None``
        Optional initial guess for the amplitude fit.
    force_C_normalized : bool, default ``False``
        If ``True``, force the fitted amplitude term to remain normalized.
    model_fn : callable or None, default ``None``
        Optional full fit model callable
        ``model_fn(t, irf, period, *params, **model_kwargs)``. When omitted,
        the default single-exponential ``C, dT, tau`` model is used.
    p0, bounds, parameter_names, model_kwargs : optional
        Initial values, bounds, names, and extra keyword arguments for
        ``model_fn``. ``p0`` is required when ``model_fn`` is provided.
    amplitude_param, delay_param, lifetime_param : str
        Parameter names used to populate result datasets. Custom HDF5
        calibration requires ``delay_param`` to be present so common-delay
        correction can still be computed.
    irf_iterations : int, default ``300``
        Number of iterations used when estimating the IRF from the reference
        data.
    eps : float, default ``1e-8``
        Numerical stability constant passed to the fitting routines.
    regularization : int, default ``0``
        Regularization strength used during IRF estimation.
    clean_irf : bool, default ``False``
        If ``True`` and ``reference_type="irf"``, apply
        [`clean_irf`][brighteyes.calibration.clean_irf] to the aligned IRF
        stack using the historical notebook settings before it is rescaled
        for output.
    irf_corrections_type : {"median", "single_ch"}, default ``"median"``
        Strategy used to choose the delay applied when building the aligned
        IRF/reference stacks. ``"median"`` uses the median fitted delay across
        finite fitted channels. ``"single_ch"`` uses each channel's own fitted
        delay, preserving the historical behavior.
    channel_skew_type : {"phase_cross_correlation"}, default ``"phase_cross_correlation"``
        Strategy used to populate ``channel_skew`` outputs. Only
        ``"phase_cross_correlation"`` is currently supported.
    channel_skew_source : {"ref", "irf", "data", "metadata"} or numpy.ndarray, default ``"ref"``
        Source used for channel-skew generation. String values select one of
        the stored calibration histograms, while a 1D NumPy array forces the
        final ``channel_skew`` values directly. When the ``data`` key is
        present, non-``data`` groups are anchored by default to the selected
        reference channel from the ``data`` group. ``"metadata"`` is reserved
        and currently raises ``NotImplementedError``.
    channel_skew_fit_reference_channel : int, default ``12``
        Reference channel index used by the local channel-skew estimator. The value is matched
        against the calibrated ``channel_index`` entries for each dataset key.
        When the default value ``12`` is not present, the middle calibrated
        channel is used automatically.
    channel_skew_fit_upsampling : int, default ``10``
        Upsampling factor forwarded to the local channel-skew estimator.
    channel_skew_fit_apodize : bool, default ``False``
        Apodization flag forwarded to the local channel-skew estimator.
    create_output : bool, default ``True``
        If ``True``, build the ``/output`` analysis group in the calibrated
        file after writing ``/calibration``.
    output_options : dict or None, default ``None``
        Optional keyword arguments forwarded to
        [`OutputBuilder`][brighteyes.io.OutputBuilder] when
        ``create_output=True``. The output builder always writes in place to
        the calibrated file; any nested ``output_path`` option is ignored.

    Notes
    -----
    The input datasets are expected to have channel-last 6D or 8D acquisition
    layout. Only one channel histogram at a time is materialized in memory, so
    the whole dataset is never converted to a NumPy array up front. Calibration
    results are written under ``<calibration_key>/results/<product>/``.
    """

    DEFAULT_DATA_KEYS = DEFAULT_DATA_KEY

    _prepare_attr_value = staticmethod(OutputBuilder._prepare_attr_value)
    _set_group_attrs = staticmethod(OutputBuilder._set_group_attrs)
    _metadata_get = staticmethod(OutputBuilder._metadata_get)
    _safe_float = staticmethod(OutputBuilder._safe_float)
    _metadata_float_first = staticmethod(OutputBuilder._metadata_float_first)
    _spatial_axis_values = staticmethod(OutputBuilder._spatial_axis_values)
    _calibrated_offset_um = staticmethod(OutputBuilder._calibrated_offset_um)

    def __init__(
        self,
        data_path: str | PathLike[Any],
        reference_path: str | PathLike[Any],
        data_key: str | Path | Iterable[str] | None = DEFAULT_DATA_KEY,
        reference_key: str | Path | Iterable[str] | dict[str, Any] | None = None,
        reference_type: str = DEFAULT_REFERENCE_TYPE,
        tau_ref: SupportsFloat | str | None = DEFAULT_TAU_REF,
        fit_mode: str = DEFAULT_FIT_MODE,
        fit_type: str = DEFAULT_FIT_TYPE,
        C_ref: SupportsFloat = DEFAULT_C_REF,
        output_path: str | PathLike[Any] | None = None,
        overwrite: bool = DEFAULT_OVERWRITE,
        channels: Iterable[SupportsIndex] | None = None,
        calibration_key: str = "calibration",
        period_ns: float | None = None,
        initial_tau: float | None = None,
        initial_dT: float | None = None,
        initial_C: float | None = None,
        force_C_normalized: bool = False,
        model_fn: Callable[..., Any] | None = None,
        p0: Any = None,
        bounds: Any = None,
        parameter_names: Iterable[str] | None = None,
        param_names: Iterable[str] | None = None,
        model_kwargs: Mapping[str, Any] | None = None,
        amplitude_param: str = "C",
        delay_param: str = "dT",
        lifetime_param: str = "tau",
        irf_iterations: int = DEFAULT_IRF_ITERATIONS,
        eps: float = 1e-8,
        regularization: int = DEFAULT_REGULARIZATION,
        clean_irf: bool = DEFAULT_CLEAN_IRF,
        irf_corrections_type: str = DEFAULT_IRF_CORRECTIONS_TYPE,
        channel_skew_type: str = DEFAULT_CHANNEL_SKEW_TYPE,
        channel_skew_source: str | np.ndarray = DEFAULT_CHANNEL_SKEW_SOURCE,
        channel_skew_fit_reference_channel: int = DEFAULT_CHANNEL_SKEW_FIT_REFERENCE_CHANNEL,
        channel_skew_fit_upsampling: int = DEFAULT_CHANNEL_SKEW_FIT_UPSAMPLING,
        channel_skew_fit_apodize: bool = DEFAULT_CHANNEL_SKEW_FIT_APODIZE,
        create_output: bool = True,
        output_options: Mapping[str, Any] | None = None,
    ) -> None:
        self.data_path = Path(data_path)
        self.reference_path = Path(reference_path)
        self.data_keys = self._normalize_key_sequence(data_key, "data_key")
        self.reference_key_map = self._normalize_reference_keys(
            reference_key, self.data_keys
        )
        self.reference_type = self._normalize_reference_type(reference_type)
        self.tau_ref = tau_ref
        self.fit_mode = fit_mode
        self.fit_type = canonical_fit_type(fit_type)
        self.C_ref = C_ref
        self.output_path = (
            Path(output_path)
            if output_path is not None
            else self._default_output_path()
        )
        self.overwrite = overwrite
        self.channels = channels
        self.calibration_key = calibration_key
        self.period_ns = period_ns
        self.initial_tau = initial_tau
        self.initial_dT = initial_dT
        self.initial_C = initial_C
        self.force_C_normalized = force_C_normalized
        self.model_fn = model_fn
        self.p0 = p0
        self.bounds = bounds
        if param_names is not None:
            if parameter_names is not None and list(parameter_names) != list(
                param_names
            ):
                raise ValueError("parameter_names and param_names cannot disagree")
            parameter_names = param_names
        self.model_kwargs = {} if model_kwargs is None else dict(model_kwargs)
        self.amplitude_param = str(amplitude_param)
        self.delay_param = str(delay_param)
        self.lifetime_param = str(lifetime_param)
        _, self.parameter_names = resolve_fit_setup(
            self.model_fn,
            self.p0,
            parameter_names,
            self.initial_C,
            self.initial_dT,
            self.initial_tau,
        )
        if self.model_fn is not None and self.delay_param not in self.parameter_names:
            raise ValueError(
                f"parameter_names must include delay_param={self.delay_param!r} "
                "when model_fn is provided so calibration delays can be stored"
            )
        self.irf_iterations = irf_iterations
        self.eps = eps
        self.regularization = regularization
        self.clean_irf = bool(clean_irf)
        self.irf_corrections_type = self._normalize_irf_corrections_type(
            irf_corrections_type
        )
        self.channel_skew_type = self._normalize_channel_skew_type(channel_skew_type)
        self.channel_skew_source = self._normalize_channel_skew_source(
            channel_skew_source
        )
        self.channel_skew_fit_reference_channel = int(
            channel_skew_fit_reference_channel
        )
        self.channel_skew_fit_upsampling = int(channel_skew_fit_upsampling)
        self.channel_skew_fit_apodize = bool(channel_skew_fit_apodize)
        self.create_output = bool(create_output)
        self.output_options = {} if output_options is None else dict(output_options)

        if self.channel_skew_fit_upsampling <= 0:
            raise ValueError("channel_skew_fit_upsampling must be a positive integer")

    @staticmethod
    def _normalize_irf_corrections_type(irf_corrections_type: str) -> str:
        normalized = str(irf_corrections_type).strip().lower()
        aliases = {
            "median": "median",
            "med": "median",
            "single_ch": "single_ch",
            "single_channel": "single_ch",
            "channel": "single_ch",
            "ch": "single_ch",
            "single": "single_ch",
            "each": "single_ch",
            "per_channel": "single_ch",
        }
        if normalized not in aliases:
            raise ValueError(
                "irf_corrections_type must be 'median' or one of "
                "'single_ch', 'single_channel', 'channel', 'ch', 'single', "
                "'each', 'per_channel'"
            )
        return aliases[normalized]

    @staticmethod
    def _normalize_channel_skew_type(channel_skew_type: str) -> str:
        normalized = str(channel_skew_type).strip().lower()
        if normalized != "phase_cross_correlation":
            raise NotImplementedError(
                "channel_skew_type values other than 'phase_cross_correlation' are not supported yet"
            )
        return "phase_cross_correlation"

    @staticmethod
    def _normalize_channel_skew_source(
        channel_skew_source: str | np.ndarray,
    ) -> str | np.ndarray:
        if isinstance(channel_skew_source, np.ndarray):
            source_array = np.asarray(channel_skew_source, dtype=float)
            if source_array.ndim != 1:
                raise ValueError(
                    "channel_skew_source array must be 1D with one value per calibrated channel"
                )
            return source_array

        normalized = str(channel_skew_source).strip().lower()
        if normalized not in {"ref", "irf", "data", "metadata"}:
            raise ValueError(
                "channel_skew_source must be 'ref', 'irf', 'data', 'metadata', or a 1D numpy.ndarray"
            )
        return normalized

    @classmethod
    def _normalize_key_sequence(
        cls, keys: str | Path | Iterable[str] | None, param_name: str
    ) -> list[str]:
        if keys is None:
            keys = cls.DEFAULT_DATA_KEYS

        if isinstance(keys, (str, Path)):
            normalized = [str(keys)]
        else:
            try:
                normalized = [str(key) for key in keys]
            except TypeError as exc:
                raise TypeError(
                    f"{param_name} must be a string or an iterable of strings"
                ) from exc

        normalized = [key for key in normalized if key]
        if not normalized:
            raise ValueError(f"{param_name} must contain at least one dataset key")
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"{param_name} must not contain duplicates")
        return normalized

    @staticmethod
    def _normalize_reference_keys(
        reference_key: str | Path | Iterable[str] | dict[str, Any] | None,
        data_keys: Sequence[str],
    ) -> dict[str, str]:
        if reference_key is None:
            return {data_key: data_key for data_key in data_keys}

        if isinstance(reference_key, dict):
            mapping = {}
            for data_key in data_keys:
                if data_key not in reference_key:
                    raise KeyError(
                        f"missing reference_key entry for data key {data_key!r}"
                    )
                mapping[data_key] = str(reference_key[data_key])
            return mapping

        if isinstance(reference_key, (str, Path)):
            reference_key_str = str(reference_key)
            return {data_key: reference_key_str for data_key in data_keys}

        try:
            reference_keys = [str(key) for key in reference_key]
        except TypeError as exc:
            raise TypeError(
                "reference_key must be None, a string, a mapping, or an iterable of strings"
            ) from exc

        if len(reference_keys) == 1:
            return {data_key: reference_keys[0] for data_key in data_keys}
        if len(reference_keys) != len(data_keys):
            raise ValueError(
                "reference_key iterable must have length 1 or match the number of data keys"
            )
        return {
            data_key: ref_key for data_key, ref_key in zip(data_keys, reference_keys)
        }

    @staticmethod
    def _normalize_reference_type(reference_type: str) -> str:
        normalized = str(reference_type).strip().lower()
        aliases = {
            "reference": "ref",
            "reference_histogram": "ref",
            "ref_histogram": "ref",
            "fluorescence_reference": "ref",
            "irf_histogram": "irf",
            "input_irf": "irf",
        }
        normalized = aliases.get(normalized, normalized)
        if normalized not in {"ref", "irf"}:
            raise ValueError("reference_type must be 'ref' or 'irf'")
        return normalized

    def _default_output_path(self) -> Path:
        suffix = self.data_path.suffix or ".h5"
        return self.data_path.with_name(f"{self.data_path.stem}_calib{suffix}")

    @staticmethod
    def _metadata_items(metadata: Any) -> list[tuple[str, Any]]:
        if metadata is None:
            return []
        if isinstance(metadata, dict):
            return list(metadata.items())
        if hasattr(metadata, "items"):
            try:
                return list(metadata.items())
            except TypeError:
                pass
        if hasattr(metadata, "__dict__") and vars(metadata):
            return [
                (key, value)
                for key, value in vars(metadata).items()
                if not key.startswith("_")
            ]

        items = []
        for key in dir(metadata):
            if key.startswith("_"):
                continue
            try:
                value = getattr(metadata, key)
            # a metadata property that fails to compute is left out of the listing
            except Exception:  # noqa: BLE001, S112
                continue
            if callable(value):
                continue
            items.append((key, value))
        return items

    @staticmethod
    def build_time_axis(
        metadata: Any, nbin: int | None = None, period_ns: float | None = None
    ) -> tuple[int, float, float, np.ndarray]:
        """Return the bin count, bin width, period and time axis in ns."""
        if nbin is None:
            metadata_nbin = Calibrator._metadata_first(
                metadata,
                (
                    "time_bins",
                    "digital_time_bins",
                    "dfd_bin_count",
                    "dfd_nbins",
                    "nbin",
                ),
            )
            if metadata_nbin is None:
                raise ValueError(
                    "metadata must provide time_bins, digital_time_bins, dfd_nbins, "
                    "or nbin, or nbin must be passed explicitly"
                )
            nbin = int(metadata_nbin)
        else:
            nbin = int(nbin)

        if nbin <= 0:
            raise ValueError("nbin must be positive")

        if period_ns is None:
            laser_frequency_mhz = Calibrator._metadata_float_first(
                metadata,
                ("laser_frequency_mhz", "laser_freq_mhz", "dfd_frequency", "dfd_freq"),
            )
            if np.isfinite(laser_frequency_mhz) and laser_frequency_mhz > 0:
                period_ns = 1e3 / laser_frequency_mhz
                dt_ns = period_ns / nbin
                t_ns = np.arange(nbin, dtype=float) * dt_ns
                return nbin, dt_ns, period_ns, t_ns

            pixel_dwell_time_us = Calibrator._metadata_float_first(
                metadata,
                (
                    "pixel_dwell_time_us",
                    "pixel_dwell_time_in_us",
                    "pixel_dwell_time",
                    "pxdwelltime",
                ),
            )
            if np.isfinite(pixel_dwell_time_us) and pixel_dwell_time_us > 0:
                dt_ns = pixel_dwell_time_us * 1000.0 / nbin
                period_ns = dt_ns * nbin
                t_ns = np.arange(nbin, dtype=float) * dt_ns
                return nbin, dt_ns, period_ns, t_ns

            time_resolution_us = Calibrator._metadata_float_first(
                metadata,
                ("time_resolution_us", "time_resolution", "dt"),
            )
            if np.isfinite(time_resolution_us) and time_resolution_us > 0:
                dt_ns = time_resolution_us * 1000.0
                period_ns = dt_ns * nbin
                t_ns = np.arange(nbin, dtype=float) * dt_ns
                return nbin, dt_ns, period_ns, t_ns

            raise ValueError(
                "metadata must provide laser_frequency_mhz/dfd_freq, "
                "pixel_dwell_time_us, time_resolution_us, or period_ns"
            )
        else:
            period_ns = float(period_ns)

        if not np.isfinite(period_ns) or period_ns <= 0:
            raise ValueError("period_ns must be a positive finite value")

        dt_ns = period_ns / nbin
        t_ns = np.arange(nbin, dtype=float) * dt_ns
        return nbin, dt_ns, period_ns, t_ns

    @staticmethod
    def _open_dataset(handle: h5py.File, key: str | None = None) -> h5py.Dataset:
        if key is not None:
            candidates = OutputBuilder._dataset_key_candidates(key)
        else:
            candidates = tuple(
                candidate
                for default_key in Calibrator.DEFAULT_DATA_KEYS
                for candidate in OutputBuilder._dataset_key_candidates(default_key)
            )

        seen = []
        non_dataset_matches = []
        for candidate in candidates:
            if candidate in seen:
                continue
            seen.append(candidate)
            if candidate not in handle:
                continue
            dataset = handle[candidate]
            if isinstance(dataset, h5py.Dataset):
                return dataset
            non_dataset_matches.append(candidate)

        tried = ", ".join(seen)
        if non_dataset_matches:
            raise TypeError(
                f"dataset key {key!r} in {handle.filename!r} resolved only to "
                f"non-dataset HDF5 nodes: {', '.join(non_dataset_matches)}"
            )
        if key is None:
            raise KeyError(
                f"no default dataset found in {handle.filename!r}; tried {tried}"
            )
        raise KeyError(
            f"dataset key {key!r} not found in {handle.filename!r}; tried {tried}"
        )

    @staticmethod
    def _validate_dataset_layout(dataset: h5py.Dataset, name: str) -> None:
        if dataset.ndim not in {6, 8}:
            raise ValueError(
                f"{name} dataset must be 6D or 8D with time and channel as the final axes, "
                f"got {dataset.shape}"
            )
        if dataset.shape[-2] <= 0 or dataset.shape[-1] <= 0:
            raise ValueError(
                f"{name} dataset must contain positive time and channel dimensions"
            )

    @staticmethod
    def _resolve_channels(
        channels: Iterable[SupportsIndex] | None, channel_count: int
    ) -> list[int]:
        if channels is None:
            return list(range(int(channel_count)))

        resolved = []
        for channel in channels:
            channel_index = int(channel)
            if channel_index < 0 or channel_index >= channel_count:
                raise IndexError(
                    f"channel {channel_index} out of range for {channel_count} channels"
                )
            resolved.append(channel_index)

        if len(set(resolved)) != len(resolved):
            raise ValueError("channels must not contain duplicates")
        return resolved

    @staticmethod
    def _resolve_reference_channel_map(
        data_dataset: h5py.Dataset, reference_dataset: h5py.Dataset
    ) -> dict[int, int]:
        data_channel_count = int(data_dataset.shape[-1])
        reference_channel_count = int(reference_dataset.shape[-1])

        if reference_channel_count == data_channel_count:
            return {channel: channel for channel in range(data_channel_count)}
        if reference_channel_count == 1:
            return {channel: 0 for channel in range(data_channel_count)}

        raise ValueError(
            "reference dataset must have either the same number of channels as data "
            "or exactly one channel"
        )

    @staticmethod
    def _sum_histogram_for_channel(
        dataset: h5py.Dataset, channel_index: int
    ) -> np.ndarray:
        nbin = int(dataset.shape[-2])
        histogram = np.zeros(nbin, dtype=np.float64)
        prefix_shape = tuple(int(size) for size in dataset.shape[:2])
        prefix_slice = (slice(None),) * max(dataset.ndim - 4, 0)

        for prefix in np.ndindex(prefix_shape):
            block = np.asarray(
                dataset[prefix + prefix_slice + (slice(None), channel_index)],
                dtype=np.float64,
            )
            histogram += block.sum(axis=tuple(range(block.ndim - 1)))

        return histogram

    @staticmethod
    def _sum_dataset_over_non_channel_axes(dataset: h5py.Dataset) -> np.ndarray:
        channel_count = int(dataset.shape[-1])
        fingerprint = np.zeros(channel_count, dtype=np.float64)
        prefix_shape = tuple(int(size) for size in dataset.shape[:2])
        prefix_slice = (slice(None),) * max(dataset.ndim - 4, 0)

        for prefix in np.ndindex(prefix_shape):
            block = np.asarray(
                dataset[prefix + prefix_slice + (slice(None), slice(None))],
                dtype=np.float64,
            )
            fingerprint += block.sum(axis=tuple(range(block.ndim - 1)))

        return fingerprint

    @staticmethod
    def _normalize_stack_to_fingerprint(
        stack: ArrayLike, fingerprint: ArrayLike
    ) -> np.ndarray:
        stack = np.asarray(stack, dtype=np.float64)
        fingerprint = np.asarray(fingerprint, dtype=np.float64)

        if stack.ndim != 2:
            raise ValueError(f"stack must have shape (t, ch), got {stack.shape}")
        if fingerprint.ndim != 1 or fingerprint.shape[0] != stack.shape[1]:
            raise ValueError(
                "fingerprint must be 1D with one entry per stack channel "
                f"(got {fingerprint.shape} for stack shape {stack.shape})"
            )

        column_sums = np.sum(stack, axis=0, keepdims=True)
        weighted: np.ndarray = np.divide(
            stack,
            column_sums,
            out=np.zeros_like(stack, dtype=np.float64),
            where=np.isfinite(column_sums) & (column_sums > 0),
        )
        weighted *= fingerprint[np.newaxis, :]
        total = float(np.sum(weighted))
        if np.isfinite(total) and total > 0:
            weighted /= total
        else:
            weighted.fill(0.0)

        return weighted

    @classmethod
    def _write_metadata_group(
        cls, parent_group: h5py.Group, group_name: str, metadata: Any
    ) -> h5py.Group:
        metadata_group = parent_group.create_group(group_name)
        for key, value in cls._metadata_items(metadata):
            metadata_group.attrs[str(key)] = cls._prepare_attr_value(value)
        return metadata_group

    @staticmethod
    def _replace_dataset(group: h5py.Group, name: str, data: ArrayLike) -> h5py.Dataset:
        if name in group:
            del group[name]
        array = np.asarray(data)
        kwargs = {}
        if array.ndim > 0 and array.size > 0:
            kwargs["compression"] = "gzip"
        return group.create_dataset(name, data=array, **kwargs)

    @classmethod
    def _replace_dataset_with_attrs(
        cls,
        group: h5py.Group,
        name: str,
        data: ArrayLike,
        attrs: Mapping[str, Any] | None = None,
    ) -> h5py.Dataset:
        dataset = cls._replace_dataset(group, name, data)
        if attrs:
            cls._set_group_attrs(dataset, attrs)
        return dataset

    @staticmethod
    def _format_tau_ref_input(tau_ref: Any) -> str | float:
        if tau_ref is None:
            return "None"
        if isinstance(tau_ref, str):
            return tau_ref
        try:
            return float(tau_ref)
        except (TypeError, ValueError):
            return str(tau_ref)

    @staticmethod
    def _format_tau_ref_input_ns(tau_ref: Any) -> float:
        try:
            value = float(tau_ref)
        except (TypeError, ValueError):
            return np.nan
        return value if np.isfinite(value) else np.nan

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
    def _std_from_variance(variance: Any) -> float:
        try:
            variance = float(variance)
        except (TypeError, ValueError):
            return np.nan
        if not np.isfinite(variance):
            return np.nan
        return float(np.sqrt(max(variance, 0.0)))

    @classmethod
    def _parameter_error_payload(
        cls,
        covariance: ArrayLike,
        dt_ns: float,
        parameter_names: Iterable[str] | None = None,
        amplitude_param: str = "C",
        delay_param: str = "dT",
        lifetime_param: str = "tau",
    ) -> dict[str, Any]:
        errors: dict[str, Any] = {
            "amplitude_err": np.nan,
            "tau_err_ns": np.nan,
            "fitted_delay_err_bins": np.nan,
            "fitted_delay_err_ns": np.nan,
        }
        covariance = np.asarray(covariance, dtype=float)
        if parameter_names is None:
            parameter_names = ["C", "dT", "tau"]
        parameter_names = list(parameter_names)
        if covariance.shape != (len(parameter_names), len(parameter_names)):
            return errors

        diag = np.diag(covariance)
        if amplitude_param in parameter_names:
            errors["amplitude_err"] = cls._std_from_variance(
                diag[parameter_names.index(amplitude_param)]
            )
        if delay_param in parameter_names:
            errors["fitted_delay_err_bins"] = cls._std_from_variance(
                diag[parameter_names.index(delay_param)]
            )
        if lifetime_param in parameter_names:
            errors["tau_err_ns"] = cls._std_from_variance(
                diag[parameter_names.index(lifetime_param)]
            )
        if np.isfinite(errors["fitted_delay_err_bins"]) and np.isfinite(dt_ns):
            errors["fitted_delay_err_ns"] = float(
                errors["fitted_delay_err_bins"] * float(dt_ns)
            )
        return errors

    @staticmethod
    def _residual_error(measured_trace: ArrayLike, fitted_trace: ArrayLike) -> float:
        try:
            data_norm = normalize_histogram_1d(
                measured_trace,
                name="measured_trace",
            )
        except ValueError:
            return np.nan

        fitted_trace = np.asarray(fitted_trace, dtype=float)
        if fitted_trace.shape != data_norm.shape:
            return np.nan
        fit_sum = float(np.sum(fitted_trace))
        if not np.isfinite(fit_sum) or fit_sum <= 0:
            return np.nan

        fit_norm = fitted_trace / fit_sum
        residual = data_norm - fit_norm
        return float(np.sqrt(np.mean(np.square(residual))))

    @staticmethod
    def _compute_irf_correction_delays(
        fit_delay_in_bins: ArrayLike, irf_corrections_type: str, data_key: str
    ) -> np.ndarray:
        fit_delay_in_bins = np.asarray(fit_delay_in_bins, dtype=float)
        correction_delay = np.full_like(fit_delay_in_bins, np.nan, dtype=float)
        finite_fit = np.isfinite(fit_delay_in_bins)

        if irf_corrections_type == "single_ch":
            correction_delay[finite_fit] = fit_delay_in_bins[finite_fit]
            return correction_delay

        if not np.any(finite_fit):
            warnings.warn(
                (
                    "Unable to compute median IRF correction delay for data key "
                    f"{data_key!r}: no finite fitted delays were found"
                ),
                RuntimeWarning,
                stacklevel=2,
            )
            return correction_delay

        correction_delay[finite_fit] = float(
            np.nanmedian(fit_delay_in_bins[finite_fit])
        )
        return correction_delay

    @staticmethod
    def _realign_histogram_stack(
        stack: ArrayLike, correction_delay_in_bins: ArrayLike, output_name: str
    ) -> np.ndarray:
        stack = np.asarray(stack, dtype=float)
        correction_delay_in_bins = np.asarray(correction_delay_in_bins, dtype=float)
        if stack.ndim != 2:
            raise ValueError(
                f"{output_name} source stack must have shape (t, ch), got {stack.shape}"
            )
        if correction_delay_in_bins.shape != (stack.shape[1],):
            raise ValueError(
                f"{output_name} correction delay must have shape ({stack.shape[1]},), "
                f"got {correction_delay_in_bins.shape}"
            )

        aligned = np.zeros_like(stack, dtype=float)
        for channel_position, correction_delay in enumerate(correction_delay_in_bins):
            if not np.isfinite(correction_delay):
                continue
            hist = stack[:, channel_position]
            if not np.isfinite(hist).all() or np.sum(hist) <= 0:
                continue
            aligned[:, channel_position] = normalize_histogram_1d(
                shift_linear(hist, correction_delay, cyclic=True),
                name=output_name,
            )
        return aligned

    @staticmethod
    def _empty_fit_payload(
        nbin: int,
        reference_type: str,
        measured_trace_histogram: ArrayLike,
        reference_trace_histogram: ArrayLike,
        irf_type: str,
        parameter_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        if parameter_names is None:
            parameter_names = ["C", "dT", "tau"]
        param_count = len(parameter_names)
        zero_hist = np.zeros(int(nbin), dtype=float)
        payload = {
            "amplitude": np.nan,
            "amplitude_err": np.nan,
            "tau_ns": np.nan,
            "tau_err_ns": np.nan,
            "tau_reference_ns": np.nan,
            "fitted_delay_bins": np.nan,
            "fitted_delay_ns": np.nan,
            "fitted_delay_err_bins": np.nan,
            "fitted_delay_err_ns": np.nan,
            "residual_error": np.nan,
            "measured_trace": np.asarray(measured_trace_histogram, dtype=float),
            "reference_trace": np.asarray(reference_trace_histogram, dtype=float),
            "irf_trace": zero_hist.copy(),
            "fitted_trace": zero_hist.copy(),
            "parameters": np.full(param_count, np.nan, dtype=float),
            "parameter_errors": np.full(param_count, np.nan, dtype=float),
            "covariance": np.full((param_count, param_count), np.nan, dtype=float),
            "irf_type": str(irf_type),
        }
        return payload

    def _prepare_output_file(self) -> Path:
        if self.output_path.resolve() == self.data_path.resolve():
            raise ValueError("output_path must be different from data_path")
        if self.output_path.exists():
            if not self.overwrite:
                raise FileExistsError(f"output file already exists: {self.output_path}")
            self.output_path.unlink()
        return self.output_path

    @classmethod
    def _copy_attrs(
        cls, target: h5py.Group | h5py.Dataset, attrs: Mapping[str, Any]
    ) -> None:
        for key, value in attrs.items():
            target.attrs[str(key)] = cls._prepare_attr_value(value)

    @staticmethod
    def _safe_int(value: Any, default: int = 0) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @classmethod
    def _metadata_float(cls, metadata: Any, key: str, default: float = np.nan) -> float:
        return cls._safe_float(cls._metadata_get(metadata, key, default), default)

    @classmethod
    def _metadata_int(cls, metadata: Any, key: str, default: int = 0) -> int:
        return cls._safe_int(cls._metadata_get(metadata, key, default), default)

    @classmethod
    def _metadata_bool(cls, metadata: Any, key: str, default: bool = False) -> bool:
        value = cls._metadata_get(metadata, key, default)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return bool(value)

    @classmethod
    def _metadata_first(
        cls, metadata: Any, keys: Iterable[str], default: Any = None
    ) -> Any:
        for key in keys:
            value = cls._metadata_get(metadata, key, None)
            if value is not None:
                return value
        return default

    @classmethod
    def _metadata_int_first(
        cls, metadata: Any, keys: Iterable[str], default: int = 0
    ) -> int:
        for key in keys:
            value = cls._metadata_get(metadata, key, None)
            if value is None:
                continue
            try:
                return int(value)
            except (TypeError, ValueError):
                continue
        return default

    @classmethod
    def _metadata_bool_first(
        cls, metadata: Any, keys: Iterable[str], default: bool = False
    ) -> bool:
        for key in keys:
            value = cls._metadata_get(metadata, key, None)
            if value is None:
                continue
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        return bool(default)

    @staticmethod
    def _pixel_spacing(range_um: float, count: int) -> float:
        range_um = Calibrator._safe_float(range_um)
        count = Calibrator._safe_int(count, 0)
        if not np.isfinite(range_um) or count <= 0:
            return np.nan
        if count == 1:
            return 0.0
        return float(range_um) / float(count - 1)

    @classmethod
    def _index_axis_values(
        cls, count: int, spacing: float, units: str
    ) -> tuple[np.ndarray, str]:
        count = int(count)
        spacing = cls._safe_float(spacing)
        if count <= 0:
            return np.asarray([], dtype=np.float64), "index"
        if np.isfinite(spacing):
            return np.arange(count, dtype=np.float64) * spacing, units
        return np.arange(count, dtype=np.float64), "index"

    @classmethod
    def _create_dataset_with_attrs(
        cls,
        group: h5py.Group,
        name: str,
        data: ArrayLike,
        attrs: Mapping[str, Any],
    ) -> h5py.Dataset:
        if name in group:
            del group[name]
        dataset = group.create_dataset(name, data=np.asarray(data))
        cls._set_group_attrs(dataset, attrs)
        return dataset

    @staticmethod
    def _canonical_data_path_for_product(product_name: str) -> str:
        if product_name == "spad":
            return "/raw/spad"
        if product_name == "aux":
            return "/raw/aux"
        if product_name == "analog":
            return "/raw/analog"
        return f"/raw/{str(product_name).strip('/')}"

    @staticmethod
    def _analog_adc_calibration_attrs(channel_count: int) -> dict[str, Any]:
        channel_count = max(0, int(channel_count))
        channel_nan_values = [float("nan")] * channel_count
        return {
            "adc_calibration_formula": (
                "voltage_v = adc_offset_v + adc_slope_v_per_adc_unit * adc_counts"
            ),
            "adc_offset_v": np.nan,
            "adc_slope_v_per_adc_unit": np.nan,
            "adc_channel_offset_v_json": json.dumps(channel_nan_values),
            "adc_channel_slope_v_per_adc_unit_json": json.dumps(channel_nan_values),
        }

    @classmethod
    def _copy_payload_dataset(
        cls,
        source_handle: h5py.File,
        data_group: h5py.Group,
        source_key: str,
        target_name: str,
        attrs: Mapping[str, Any],
        *,
        required: bool = False,
    ) -> h5py.Dataset | None:
        try:
            source_dataset = cls._open_dataset(source_handle, source_key)
        except KeyError:
            if required:
                raise
            return None

        if target_name in data_group:
            del data_group[target_name]
        source_handle.copy(source_dataset.name, data_group, name=target_name)
        target_dataset = data_group[target_name]
        cls._set_group_attrs(target_dataset, attrs)
        if target_dataset.ndim == 8 and "axis_order" in target_dataset.attrs:
            channel_axis_name = str(target_dataset.attrs["axis_order"]).split(",")[-1]
            target_dataset.attrs["axis_order"] = (
                "repetition,z,y,x,circular_repetition,circular_point,"
                f"time_bin,{channel_axis_name}"
            )
            target_dataset.attrs["axis_4"] = "circular_repetition"
            target_dataset.attrs["axis_5"] = "circular_point"
            target_dataset.attrs["axis_6"] = "time_bin"
            target_dataset.attrs["axis_7"] = channel_axis_name
        target_dataset.attrs["actual_source_path"] = source_dataset.name
        target_dataset.attrs["shape_json"] = json.dumps(list(target_dataset.shape))
        target_dataset.attrs["dtype_preserved_from_source"] = True
        return target_dataset

    @classmethod
    def _copy_legacy_groups(
        cls, source_handle: h5py.File, data_group: h5py.Group
    ) -> h5py.Group:
        legacy_group = data_group.require_group("legacy")
        cls._set_group_attrs(
            legacy_group,
            {
                "description": (
                    "Verbatim legacy BrightEyes-MCS root attributes and configuration groups."
                ),
                "source_file": source_handle.filename,
                "use_for_analysis": "Prefer /raw/metadata for normalized analysis metadata.",
            },
        )

        root_attrs_group = legacy_group.require_group("root_attrs")
        cls._copy_attrs(root_attrs_group, source_handle.attrs)

        copied_paths = []
        legacy_sources = {
            "configurationGUI": ("configurationGUI", "raw/legacy/configurationGUI"),
            "configurationGUI_beforeStart": (
                "configurationGUI_beforeStart",
                "raw/legacy/configurationGUI_beforeStart",
            ),
            "configurationFPGA": ("configurationFPGA", "raw/legacy/configurationFPGA"),
            "configurationSpadFCSmanager": (
                "configurationSpadFCSmanager",
                "raw/legacy/configurationSpadFCSmanager",
            ),
            "rawStreamAcquisition": (
                "rawStreamAcquisition",
                "raw/legacy/rawStreamAcquisition",
            ),
        }
        for target_name, candidates in legacy_sources.items():
            for candidate in candidates:
                if candidate not in source_handle:
                    continue
                if target_name in legacy_group:
                    del legacy_group[target_name]
                source_handle.copy(
                    source_handle[candidate], legacy_group, name=target_name
                )
                copied_paths.append(f"/{candidate}")
                break

        legacy_group.attrs["source_group_paths_json"] = json.dumps(copied_paths)
        return legacy_group

    def _safe_time_axis(
        self, metadata: Any, timebins: int
    ) -> tuple[int, float, float, np.ndarray, str, list[str]]:
        try:
            nbin, dt_ns, period_ns, t_ns = self.build_time_axis(
                metadata,
                nbin=timebins,
                period_ns=self.period_ns,
            )
            return nbin, dt_ns, period_ns, t_ns, "ns", []
        # any failure falls back to a bin-index axis, with the error in the messages
        except Exception as exc:  # noqa: BLE001
            return (
                int(timebins),
                np.nan,
                np.nan,
                np.arange(int(timebins), dtype=np.float64),
                "index",
                [f"unable to infer digital time axis in ns: {exc}"],
            )

    def _write_data_metadata_and_axes(
        self,
        output_handle: h5py.File,
        data_group: h5py.Group,
        data_metadata: Any,
        primary_dataset: h5py.Dataset,
        extra_dataset: h5py.Dataset | None = None,
        analog_dataset: h5py.Dataset | None = None,
    ) -> None:
        metadata_group = data_group.require_group("metadata")
        axes_group = data_group.require_group("axes")

        shape = tuple(int(size) for size in primary_dataset.shape)
        nrep, nz, ny, nx = shape[:4]
        digital_time_bins = int(shape[-2])
        primary_channel_count = int(shape[-1])
        extra_channel_count = (
            int(extra_dataset.shape[-1]) if extra_dataset is not None else 0
        )
        analog_channel_count = (
            int(analog_dataset.shape[-1]) if analog_dataset is not None else 0
        )
        analog_time_bins = (
            int(analog_dataset.shape[-2]) if analog_dataset is not None else 0
        )

        range_x_um = self._metadata_float_first(
            data_metadata, ("range_x_um", "rangex", "range_x")
        )
        range_y_um = self._metadata_float_first(
            data_metadata, ("range_y_um", "rangey", "range_y")
        )
        range_z_um = self._metadata_float_first(
            data_metadata, ("range_z_um", "rangez", "range_z")
        )
        offset_x_um = self._calibrated_offset_um(data_metadata, "x")
        offset_y_um = self._calibrated_offset_um(data_metadata, "y")
        offset_z_um = self._calibrated_offset_um(data_metadata, "z")
        pixel_size_x_um = self._metadata_float_first(
            data_metadata,
            ("pixel_size_x_um", "dx"),
            self._pixel_spacing(range_x_um, nx),
        )
        pixel_size_y_um = self._metadata_float_first(
            data_metadata,
            ("pixel_size_y_um", "dy"),
            self._pixel_spacing(range_y_um, ny),
        )
        pixel_size_z_um = self._metadata_float_first(
            data_metadata,
            ("pixel_size_z_um", "dz"),
            self._pixel_spacing(range_z_um, nz),
        )
        time_resolution_us = self._metadata_float_first(
            data_metadata,
            ("time_resolution_us", "time_resolution", "dt"),
        )
        base_time_bins = self._metadata_int_first(
            data_metadata,
            (
                "base_time_bins_per_pixel",
                "base_timebins_per_pixel",
                "timebin_per_pixel",
                "nbin",
            ),
            digital_time_bins,
        )
        dfd_active = self._metadata_bool_first(
            data_metadata,
            ("dfd_active", "dfd_activate"),
            False,
        )
        acquisition_mode = "dfd" if dfd_active else "normal"
        timing_reference = "laser_period" if dfd_active else "pixel_dwell"
        pixel_dwell_time_us = self._metadata_float_first(
            data_metadata,
            (
                "pixel_dwell_time_us",
                "pixel_dwell_time_in_us",
                "pixel_dwell_time",
                "pxdwelltime",
            ),
            time_resolution_us * base_time_bins
            if np.isfinite(time_resolution_us) and base_time_bins > 0
            else np.nan,
        )
        (
            _,
            digital_time_bin_ns,
            time_axis_period_ns,
            digital_time_axis,
            time_units,
            warnings_list,
        ) = self._safe_time_axis(data_metadata, digital_time_bins)

        explicit_period_ns = self._safe_float(getattr(self, "period_ns", np.nan))
        if np.isfinite(explicit_period_ns) and explicit_period_ns > 0:
            laser_frequency_mhz = 1000.0 / explicit_period_ns
        elif (
            dfd_active and np.isfinite(time_axis_period_ns) and time_axis_period_ns > 0
        ):
            laser_frequency_mhz = 1000.0 / time_axis_period_ns
        else:
            laser_frequency_mhz = self._metadata_float_first(
                data_metadata,
                ("laser_frequency_mhz", "laser_freq_mhz", "dfd_frequency", "dfd_freq"),
            )

        laser_period_ns = (
            1000.0 / laser_frequency_mhz
            if np.isfinite(laser_frequency_mhz) and laser_frequency_mhz > 0
            else np.nan
        )
        analog_time_bin_ns = (
            time_resolution_us * 1000.0 if np.isfinite(time_resolution_us) else np.nan
        )
        if dfd_active:
            dfd_time_bins = self._metadata_int_first(
                data_metadata,
                ("dfd_time_bins", "DFDnbins"),
                digital_time_bins,
            )
        else:
            dfd_time_bins = 0
        if dfd_active and dfd_time_bins > 0 and dfd_time_bins != digital_time_bins:
            warnings_list.append(
                "DFD time-bin metadata differs from /raw/spad shape; dataset shape is authoritative"
            )

        frame_time_s = self._metadata_float_first(
            data_metadata, ("frame_time_s", "frame_time", "frametime")
        )
        if not np.isfinite(frame_time_s) and np.isfinite(pixel_dwell_time_us):
            frame_time_s = pixel_dwell_time_us * nx * ny / 1e6
        volume_time_s = self._metadata_float_first(data_metadata, ("volume_time_s",))
        if not np.isfinite(volume_time_s) and np.isfinite(frame_time_s):
            volume_time_s = frame_time_s * nz
        acquisition_duration_s = self._metadata_float_first(
            data_metadata,
            ("acquisition_duration_s", "duration"),
        )
        if not np.isfinite(acquisition_duration_s) and np.isfinite(volume_time_s):
            acquisition_duration_s = volume_time_s * nrep
        time_bins_meaning = (
            "DFD histogram bins per pixel"
            if dfd_active
            else "digital FIFO time bins per pixel"
        )

        metadata_attrs = {
            "description": (
                "Normalized acquisition metadata derived from BrightEyes-MCS legacy configuration."
            ),
            "source_file": str(self.data_path),
            "source_data_format_version": output_handle.attrs.get(
                "source_data_format_version",
                "unknown",
            ),
            "source_comment": self._metadata_get(data_metadata, "comment", ""),
            "legacy_path": BRIGHTEYES_H5_LEGACY_PATH,
            "axes_path": BRIGHTEYES_H5_AXES_PATH,
            "data_spad_path": "/raw/spad",
            "data_aux_path": "/raw/aux" if extra_dataset is not None else "",
            "data_analog_path": "/raw/analog" if analog_dataset is not None else "",
            "acquisition_mode": acquisition_mode,
            "dfd_active": dfd_active,
            "timing_reference": timing_reference,
            "time_bins": digital_time_bins,
            "time_bins_meaning": time_bins_meaning,
            "nrep": nrep,
            "nz": nz,
            "ny": ny,
            "nx": nx,
            "digital_time_bins": digital_time_bins,
            "analog_time_bins": analog_time_bins,
            "spad_channel_count": primary_channel_count,
            "aux_channel_count": extra_channel_count,
            "analog_channel_count": analog_channel_count,
            "range_x_um": range_x_um,
            "range_y_um": range_y_um,
            "range_z_um": range_z_um,
            "offset_x_um": offset_x_um,
            "offset_y_um": offset_y_um,
            "offset_z_um": offset_z_um,
            "pixel_size_x_um": pixel_size_x_um,
            "pixel_size_y_um": pixel_size_y_um,
            "pixel_size_z_um": pixel_size_z_um,
            "time_resolution_us": time_resolution_us,
            "pixel_dwell_time_us": pixel_dwell_time_us,
            "pixel_dwell_time_ns": (
                pixel_dwell_time_us * 1000.0
                if np.isfinite(pixel_dwell_time_us)
                else np.nan
            ),
            "laser_frequency_mhz": laser_frequency_mhz,
            "laser_period_ns": laser_period_ns,
            "time_bin_ns": digital_time_bin_ns,
            "digital_time_bin_ns": digital_time_bin_ns,
            "analog_time_bin_ns": analog_time_bin_ns,
            "frame_time_s": frame_time_s,
            "volume_time_s": volume_time_s,
            "acquisition_duration_s": acquisition_duration_s,
            "snake_walk_xy": self._metadata_bool_first(
                data_metadata, ("snake_walk_xy", "snake"), False
            ),
            "snake_walk_z": self._metadata_bool_first(
                data_metadata, ("snake_walk_z", "snake_z"), False
            ),
            "subpixel_scan_mode": "circular" if primary_dataset.ndim == 8 else "none",
            "circular_point_count": int(shape[5]) if primary_dataset.ndim == 8 else 1,
            "circular_repetition_count": int(shape[4])
            if primary_dataset.ndim == 8
            else 1,
            "metadata_warnings_json": json.dumps(warnings_list),
        }
        self._set_group_attrs(metadata_group, metadata_attrs)

        acquisition_group = metadata_group.require_group("acquisition")
        scan_group = acquisition_group.require_group("scan")
        timing_group = acquisition_group.require_group("timing")
        fifo_group = acquisition_group.require_group("fifo")
        channels_group = acquisition_group.require_group("channels")
        scan_attrs = {
            key: metadata_attrs[key]
            for key in (
                "subpixel_scan_mode",
                "nx",
                "ny",
                "nz",
                "nrep",
                "range_x_um",
                "range_y_um",
                "range_z_um",
                "offset_x_um",
                "offset_y_um",
                "offset_z_um",
                "pixel_size_x_um",
                "pixel_size_y_um",
                "pixel_size_z_um",
                "snake_walk_xy",
                "snake_walk_z",
                "circular_point_count",
                "circular_repetition_count",
            )
        }
        scan_attrs.update(
            {
                "spatial_scan_mode": "raster",
                "circular_active": primary_dataset.ndim == 8,
            }
        )
        self._set_group_attrs(scan_group, scan_attrs)
        self._set_group_attrs(
            timing_group,
            {
                "acquisition_mode": acquisition_mode,
                "timing_reference": timing_reference,
                "time_resolution_us": time_resolution_us,
                "base_time_bins_per_pixel": base_time_bins,
                "time_bins": digital_time_bins,
                "time_bins_meaning": time_bins_meaning,
                "digital_time_bins": digital_time_bins,
                "analog_time_bins": analog_time_bins,
                "digital_time_bin_ns": digital_time_bin_ns,
                "analog_time_bin_ns": analog_time_bin_ns,
                "pixel_dwell_time_us": pixel_dwell_time_us,
                "pixel_dwell_time_ns": metadata_attrs["pixel_dwell_time_ns"],
                "laser_frequency_mhz": laser_frequency_mhz,
                "laser_period_ns": laser_period_ns,
                "dfd_active": dfd_active,
                "dfd_time_bins": dfd_time_bins,
                "dfd_trigger_selector": self._metadata_int_first(
                    data_metadata, ("dfd_trigger_selector",), -1
                ),
                "dfd_laser_sync_debug": self._metadata_bool_first(
                    data_metadata,
                    ("dfd_laser_sync_debug",),
                    False,
                ),
                "metadata_warnings_json": json.dumps(warnings_list),
            },
        )
        self._set_group_attrs(
            fifo_group,
            {
                "digital_fifo_active": True,
                "analog_fifo_active": analog_dataset is not None,
                "spad_source_path": "/raw/spad",
                "aux_source_path": "/raw/aux" if extra_dataset is not None else "",
                "analog_source_path": "/raw/analog"
                if analog_dataset is not None
                else "",
                "spad_dtype": str(primary_dataset.dtype),
                "aux_dtype": str(extra_dataset.dtype)
                if extra_dataset is not None
                else "",
                "analog_dtype": str(analog_dataset.dtype)
                if analog_dataset is not None
                else "",
                "spad_shape_json": json.dumps(list(primary_dataset.shape)),
                "aux_shape_json": (
                    json.dumps(list(extra_dataset.shape))
                    if extra_dataset is not None
                    else "[]"
                ),
                "analog_shape_json": (
                    json.dumps(list(analog_dataset.shape))
                    if analog_dataset is not None
                    else "[]"
                ),
            },
        )
        self._set_group_attrs(
            channels_group,
            {
                "spad_channel_count": primary_channel_count,
                "aux_channel_count": extra_channel_count,
                "analog_channel_count": analog_channel_count,
                "detector_channel_axis_path": "/raw/axes/detector_channel_index",
                "aux_channel_axis_path": "/raw/axes/aux_channel_index",
                "analog_channel_axis_path": "/raw/axes/analog_channel_index",
                "detector_channel_labels_json": "[]",
                "aux_channel_labels_json": "[]",
                "analog_channel_labels_json": json.dumps(
                    [f"analog_{index}" for index in range(analog_channel_count)]
                ),
            },
        )

        self._set_group_attrs(
            axes_group,
            {
                "description": "Physical and logical axes for measured payload and derived products.",
            },
        )
        self._create_dataset_with_attrs(
            axes_group,
            "repetition_index",
            np.arange(nrep, dtype=np.int64),
            {"axis": "repetition", "units": "index", "long_name": "repetition index"},
        )
        for name, count, range_um, offset_um, pixel_size_um, axis in (
            ("z_um", nz, range_z_um, offset_z_um, pixel_size_z_um, "z"),
            ("y_um", ny, range_y_um, offset_y_um, pixel_size_y_um, "y"),
            ("x_um", nx, range_x_um, offset_x_um, pixel_size_x_um, "x"),
        ):
            values, units = self._spatial_axis_values(count, range_um, offset_um)
            self._create_dataset_with_attrs(
                axes_group,
                name,
                values,
                {
                    "axis": axis,
                    "units": units,
                    "long_name": f"{axis} position",
                    "range_um": range_um,
                    "offset_um": offset_um,
                    "pixel_size_um": pixel_size_um,
                    "coordinate_rule": "linspace(offset_um - range_um/2, offset_um + range_um/2, n)",
                },
            )
        self._create_dataset_with_attrs(
            axes_group,
            "digital_time_ns",
            digital_time_axis,
            {
                "axis": "time_bin",
                "units": time_units,
                "long_name": "digital FIFO time axis",
                "acquisition_mode": acquisition_mode,
                "timing_reference": timing_reference,
                "time_bins": digital_time_bins,
                "time_bins_meaning": time_bins_meaning,
                "bin_width_ns": digital_time_bin_ns,
            },
        )
        if analog_dataset is not None:
            analog_axis, analog_units = self._index_axis_values(
                analog_time_bins,
                analog_time_bin_ns,
                "ns",
            )
            self._create_dataset_with_attrs(
                axes_group,
                "analog_time_ns",
                analog_axis,
                {
                    "axis": "time_bin",
                    "units": analog_units,
                    "long_name": "analog FIFO time axis",
                    "time_bins": analog_time_bins,
                    "bin_width_ns": analog_time_bin_ns,
                },
            )
        self._create_dataset_with_attrs(
            axes_group,
            "detector_channel_index",
            np.arange(primary_channel_count, dtype=np.int64),
            {
                "axis": "detector_channel",
                "units": "index",
                "long_name": "detector channel index",
            },
        )
        if extra_dataset is not None:
            self._create_dataset_with_attrs(
                axes_group,
                "aux_channel_index",
                np.arange(extra_channel_count, dtype=np.int64),
                {
                    "axis": "aux_channel",
                    "units": "index",
                    "long_name": "auxiliary digital channel index",
                },
            )
        if analog_dataset is not None:
            self._create_dataset_with_attrs(
                axes_group,
                "analog_channel_index",
                np.arange(analog_channel_count, dtype=np.int64),
                {
                    "axis": "analog_channel",
                    "units": "index",
                    "long_name": "analog channel index",
                },
            )

    def _initialize_schema_005(
        self, output_handle: h5py.File, data_handle: h5py.File, data_metadata: Any
    ) -> None:
        self._set_group_attrs(
            output_handle,
            {
                "data_format_version": BRIGHTEYES_H5_DATA_FORMAT_VERSION,
                "schema_name": BRIGHTEYES_H5_SCHEMA_NAME,
                "schema_variant": BRIGHTEYES_H5_SCHEMA_VARIANT,
                "file_kind": "calibrated_measurement",
                "default": "/raw/spad",
                "data_path": BRIGHTEYES_H5_DATA_PATH,
                "metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                "axes_path": BRIGHTEYES_H5_AXES_PATH,
                "legacy_path": BRIGHTEYES_H5_LEGACY_PATH,
                "calibration_path": f"/{self.calibration_key.strip('/')}",
                "output_path": BRIGHTEYES_H5_OUTPUT_PATH,
                "contains_measured_payload": True,
                "contains_legacy_configuration": True,
                "contains_calibration": True,
                "contains_output": self.create_output,
                "compatibility_root_configuration_groups": False,
                "source_data_format_version": data_handle.attrs.get(
                    "data_format_version", "unknown"
                ),
                "comment": data_handle.attrs.get("comment", ""),
            },
        )

        data_group = output_handle.create_group("raw")
        self._set_group_attrs(
            data_group,
            {
                "description": (
                    "Measured BrightEyes-MCS payload with normalized metadata, axes, "
                    "and legacy configuration."
                ),
                "source_file": str(self.data_path),
                "source_data_format_version": data_handle.attrs.get(
                    "data_format_version", "unknown"
                ),
                "source_root_default": data_handle.attrs.get("default", ""),
                "source_payload_paths_json": json.dumps(
                    [
                        path
                        for path in (
                            "/data",
                            "/data_channels_extra",
                            "/data_analog",
                            "/thumbnail",
                        )
                        if path.strip("/") in data_handle
                    ]
                ),
                "values_preserved": True,
                "shape_preserved": True,
                "dtype_preserved": True,
                "spad": "/raw/spad",
                "aux": "/raw/aux",
                "analog": "/raw/analog",
                "thumbnail": "/thumbnail",
                "metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                "axes_path": BRIGHTEYES_H5_AXES_PATH,
                "legacy_path": BRIGHTEYES_H5_LEGACY_PATH,
                "source_axis_order": "repetition,z,y,x,time_bin,channel",
                "note": (
                    "Dataset attrs are added for readability; numeric payload values are unchanged."
                ),
            },
        )

        primary_dataset = self._copy_payload_dataset(
            data_handle,
            data_group,
            "data",
            "spad",
            {
                "data_role": "spad_detector_counts",
                "long_name": "SPAD digital detector photon counts",
                "description": "Photon counts decoded from the BrightEyes-MCS digital FIFO.",
                "source_input_path": "/data",
                "source_fifo": "FIFO",
                "source_key": "data",
                "units": "counts",
                "axis_order": "repetition,z,y,x,time_bin,detector_channel",
                "axis_0": "repetition",
                "axis_1": "z",
                "axis_2": "y",
                "axis_3": "x",
                "axis_4": "time_bin",
                "axis_5": "detector_channel",
                "time_axis_index": -2,
                "channel_axis_index": -1,
                "time_axis_path": "/raw/axes/digital_time_ns",
                "channel_axis_path": "/raw/axes/detector_channel_index",
                "metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                "legacy_metadata_path": BRIGHTEYES_H5_LEGACY_PATH,
                "calibration_result_path": "/calibration/results/spad",
                "expected_shape_source": (
                    "configurationFPGA/configurationSpadFCSmanager plus dataset shape"
                ),
            },
            required=True,
        )
        extra_dataset = self._copy_payload_dataset(
            data_handle,
            data_group,
            "data_channels_extra",
            "aux",
            {
                "data_role": "auxiliary_digital_counts",
                "long_name": "auxiliary digital FIFO counts",
                "description": "Auxiliary digital channels decoded from the BrightEyes-MCS digital FIFO.",
                "source_input_path": "/data_channels_extra",
                "source_fifo": "FIFO",
                "source_key": "data_channels_extra",
                "units": "counts",
                "axis_order": "repetition,z,y,x,time_bin,aux_channel",
                "axis_0": "repetition",
                "axis_1": "z",
                "axis_2": "y",
                "axis_3": "x",
                "axis_4": "time_bin",
                "axis_5": "aux_channel",
                "time_axis_index": -2,
                "channel_axis_index": -1,
                "time_axis_path": "/raw/axes/digital_time_ns",
                "channel_axis_path": "/raw/axes/aux_channel_index",
                "metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                "legacy_metadata_path": BRIGHTEYES_H5_LEGACY_PATH,
                "calibration_result_path": "/calibration/results/aux",
            },
            required=False,
        )
        analog_dataset = self._copy_payload_dataset(
            data_handle,
            data_group,
            "data_analog",
            "analog",
            {
                "data_role": "analog_fifo",
                "long_name": "analog FIFO samples",
                "description": "Analog FIFO samples copied from the BrightEyes-MCS input file.",
                "source_input_path": "/data_analog",
                "source_fifo": "FIFOAnalog",
                "source_key": "data_analog",
                "units": "adc_counts",
                "axis_order": "repetition,z,y,x,time_bin,analog_channel",
                "time_axis_index": -2,
                "channel_axis_index": -1,
                "time_axis_path": "/raw/axes/analog_time_ns",
                "channel_axis_path": "/raw/axes/analog_channel_index",
                "metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                "legacy_metadata_path": BRIGHTEYES_H5_LEGACY_PATH,
                "calibration_result_path": "",
            },
            required=False,
        )
        if analog_dataset is not None:
            self._set_group_attrs(
                analog_dataset,
                self._analog_adc_calibration_attrs(analog_dataset.shape[-1]),
            )
        self._copy_payload_dataset(
            data_handle,
            output_handle,
            "thumbnail",
            "thumbnail",
            {
                "data_role": "preview_thumbnail",
                "long_name": "preview thumbnail",
                "description": "Preview JPEG bytes copied from the BrightEyes-MCS input file.",
                "source_input_path": "/thumbnail",
                "units": "encoded_bytes",
            },
            required=False,
        )
        self._copy_legacy_groups(data_handle, data_group)
        self._write_data_metadata_and_axes(
            output_handle,
            data_group,
            data_metadata,
            primary_dataset,
            extra_dataset=extra_dataset,
            analog_dataset=analog_dataset,
        )

        output_group = output_handle.create_group("output")
        self._set_group_attrs(
            output_group,
            {
                "description": "Derived analysis outputs. Measured payload is stored under /raw.",
                "source_data_path": "/raw/spad",
                "source_aux_data_path": "/raw/aux" if extra_dataset is not None else "",
                "metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                "axes_path": BRIGHTEYES_H5_AXES_PATH,
                "legacy_path": BRIGHTEYES_H5_LEGACY_PATH,
                "default": "",
                "run_count": 0,
            },
        )

    @staticmethod
    def _calibration_product_name(data_key: str) -> str:
        normalized = str(data_key).strip("/")
        product_map = {
            "data": "spad",
            "spad": "spad",
            "raw/spad": "spad",
            "data_channels_extra": "aux",
            "aux": "aux",
            "raw/aux": "aux",
        }
        if normalized in product_map:
            return product_map[normalized]
        return normalized.replace("/", "_")

    @staticmethod
    def _source_axes_for_dataset(dataset: h5py.Dataset) -> str:
        if dataset.ndim == 6:
            return "repetition,z,y,x,time_bin,channel"
        if dataset.ndim == 8:
            return (
                "repetition,z,y,x,circular_repetition,circular_point,time_bin,channel"
            )
        return ",".join(f"axis_{index}" for index in range(dataset.ndim))

    @staticmethod
    def _source_reduction_axes_for_dataset(dataset: h5py.Dataset) -> str:
        if dataset.ndim == 6:
            return "repetition,z,y,x"
        if dataset.ndim == 8:
            return "repetition,z,y,x,circular_repetition,circular_point"
        return ",".join(f"axis_{index}" for index in range(max(dataset.ndim - 2, 0)))

    @staticmethod
    def _subpixel_scan_mode_for_dataset(dataset: h5py.Dataset) -> str:
        return "circular" if dataset.ndim == 8 else "none"

    @staticmethod
    def _source_fifo_for_product(product_name: str) -> str:
        if product_name == "spad":
            return "FIFO"
        if product_name == "aux":
            return "FIFO_extra"
        return ""

    def _get_target_group(
        self, calibration_group: h5py.Group, product_name: str
    ) -> h5py.Group:
        results_group = calibration_group.require_group("results")
        if product_name in results_group:
            del results_group[product_name]
        return results_group.create_group(product_name)

    @staticmethod
    def _channel_skew_source_attr_value(channel_skew_source: str | np.ndarray) -> str:
        if isinstance(channel_skew_source, np.ndarray):
            return "ext"
        return str(channel_skew_source)

    def _resolve_channel_skew_reference_position(
        self, channel_index: ArrayLike, data_key: str
    ) -> tuple[int, int]:
        channel_index = np.asarray(channel_index, dtype=int)
        matches = np.flatnonzero(
            channel_index == self.channel_skew_fit_reference_channel
        )
        if matches.size > 0:
            resolved_position = int(matches[0])
            return resolved_position, int(channel_index[resolved_position])

        if (
            self.channel_skew_fit_reference_channel
            == DEFAULT_CHANNEL_SKEW_FIT_REFERENCE_CHANNEL
        ):
            resolved_position = int(len(channel_index) // 2)
            return resolved_position, int(channel_index[resolved_position])

        raise ValueError(
            "channel_skew_fit_reference_channel="
            f"{self.channel_skew_fit_reference_channel} is not present in the calibrated "
            f"channel_index for data key {data_key!r}"
        )

    def _validate_channel_skew_configuration(
        self, channel_index: ArrayLike, data_key: str
    ) -> None:
        channel_index = np.asarray(channel_index, dtype=int)
        source = self.channel_skew_source

        if isinstance(source, np.ndarray):
            if source.shape != (len(channel_index),):
                raise ValueError(
                    "channel_skew_source array must have shape "
                    f"({len(channel_index)},) for data key {data_key!r}, got {source.shape}"
                )
            return

        if source == "metadata":
            raise NotImplementedError(
                "channel_skew_source='metadata' must still be implemented"
            )

        if source == "ref" and self.reference_type != "ref":
            raise ValueError(
                f"channel_skew_source='ref' is not available for data key {data_key!r} "
                f"when reference_type={self.reference_type!r}"
            )

    @staticmethod
    def _validate_channel_skew_source_histogram(
        calib: ArrayLike, channel_count: int, data_key: str, source_name: str
    ) -> np.ndarray:
        calib = np.asarray(calib, dtype=float)
        if calib.ndim != 2 or calib.shape[1] != channel_count:
            raise ValueError(
                f"channel skew source {source_name!r} for data key {data_key!r} must have shape "
                f"(t, {channel_count}), got {calib.shape}"
            )
        return calib

    def _run_shift_vectors(
        self, calib: np.ndarray, reference_position: int, data_key: str
    ) -> tuple[np.ndarray, np.ndarray]:
        reference_hist = calib[:, reference_position : reference_position + 1]
        shifts_1d, errors_1d, _ = estimate_channel_skew(
            calib,
            reference_hist=reference_hist,
            reference_channel=0,
            upsampling=self.channel_skew_fit_upsampling,
            apodize=self.channel_skew_fit_apodize,
        )

        shifts_1d = np.asarray(shifts_1d, dtype=float)
        errors_1d = np.asarray(errors_1d, dtype=float)
        if shifts_1d.shape != (calib.shape[1],) or errors_1d.shape != (calib.shape[1],):
            raise ValueError(
                f"estimate_channel_skew returned unexpected shapes for data key {data_key!r}: "
                f"shifts={shifts_1d.shape}, errors={errors_1d.shape}"
            )

        channel_numbers = np.arange(calib.shape[1], dtype=float)
        shifts = np.column_stack((channel_numbers, shifts_1d))
        errors = np.column_stack((np.full(calib.shape[1], np.nan), errors_1d))
        return shifts, errors

    def _compute_channel_skew(
        self,
        channel_index: ArrayLike,
        source_histograms: Mapping[str, ArrayLike],
        data_key: str,
        channel_skew_cache: Mapping[str, Mapping[str, Any]],
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        channel_index = np.asarray(channel_index, dtype=int)
        channel_count = len(channel_index)
        source = self.channel_skew_source

        if isinstance(source, np.ndarray):
            if source.shape != (channel_count,):
                raise ValueError(
                    "channel_skew_source array must have shape "
                    f"({channel_count},) for data key {data_key!r}, got {source.shape}"
                )
            return (
                np.asarray(source, dtype=float),
                np.full(channel_count, np.nan, dtype=float),
                {
                    "reference_data_key": data_key,
                    "reference_channel_resolved": np.nan,
                    "reference_position": np.nan,
                    "ext_data": np.asarray(source, dtype=float),
                },
            )

        if source == "metadata":
            raise NotImplementedError(
                "channel_skew_source='metadata' must still be implemented"
            )

        if source not in source_histograms:
            raise ValueError(
                f"channel_skew_source={source!r} is not available for data key {data_key!r}"
            )

        calib = self._validate_channel_skew_source_histogram(
            source_histograms[source],
            channel_count,
            data_key,
            source,
        )

        reference_data_key = data_key
        reference_channel_index = channel_index
        reference_sources = source_histograms

        if self._calibration_product_name(data_key) != "spad":
            primary_cache_key = "spad"
            if primary_cache_key in channel_skew_cache:
                reference_data_key = primary_cache_key
                reference_channel_index = np.asarray(
                    channel_skew_cache[primary_cache_key]["channel_index"],
                    dtype=int,
                )
                reference_sources = channel_skew_cache[primary_cache_key]["sources"]

        if source not in reference_sources:
            raise ValueError(
                f"channel_skew_source={source!r} is not available in reference data key "
                f"{reference_data_key!r} for data key {data_key!r}"
            )

        reference_source_hist = self._validate_channel_skew_source_histogram(
            reference_sources[source],
            len(reference_channel_index),
            reference_data_key,
            source,
        )
        reference_position, reference_channel_resolved = (
            self._resolve_channel_skew_reference_position(
                reference_channel_index,
                reference_data_key,
            )
        )

        if reference_data_key == data_key:
            shift_input = calib
            shift_reference_position = reference_position
        else:
            shift_input = np.concatenate(
                [
                    calib,
                    reference_source_hist[
                        :, reference_position : reference_position + 1
                    ],
                ],
                axis=1,
            )
            shift_reference_position = channel_count

        shifts, errors = self._run_shift_vectors(
            shift_input,
            shift_reference_position,
            data_key,
        )

        return (
            shifts[:channel_count, 1],
            errors[:channel_count, 1],
            {
                "reference_data_key": reference_data_key,
                "reference_channel_resolved": reference_channel_resolved,
                "reference_position": reference_position,
                "ext_data": None,
            },
        )

    def calibrate(self) -> str:
        """Write the calibrated data to the output file and return its path."""
        data_metadata = load_legacy_metadata(str(self.data_path))
        reference_metadata = load_legacy_metadata(str(self.reference_path))
        output_path = self._prepare_output_file()

        with (
            h5py.File(self.data_path, "r") as data_handle,
            h5py.File(self.reference_path, "r") as reference_handle,
            h5py.File(output_path, "w") as output_handle,
        ):
            self._initialize_schema_005(output_handle, data_handle, data_metadata)

            if self.calibration_key in output_handle:
                del output_handle[self.calibration_key]
            calibration_group = output_handle.create_group(self.calibration_key)

            self._set_group_attrs(
                calibration_group,
                {
                    "calibrated_products_json": "[]",
                    "reference_type": self.reference_type,
                    "reference_product_map_json": "{}",
                    "fit_mode": self.fit_mode,
                    "fit_type": self.fit_type,
                    "residual_error_metric": "rmse_normalized_histograms",
                    "C_ref": self.C_ref,
                    "tau_ref_input_ns": self._format_tau_ref_input_ns(self.tau_ref),
                    "irf_iterations": self.irf_iterations,
                    "eps": self.eps,
                    "regularization": self.regularization,
                    "clean_irf": self.clean_irf,
                    "irf_corrections_type": self.irf_corrections_type,
                    "channel_skew_type": self.channel_skew_type,
                    "channel_skew_source": self._channel_skew_source_attr_value(
                        self.channel_skew_source
                    ),
                    "source_reduction_axes": "",
                    "metadata_path": f"/{self.calibration_key.strip('/')}/metadata",
                    "source_metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                    "axes_path": f"/{self.calibration_key.strip('/')}/axes",
                    "source_axes_path": BRIGHTEYES_H5_AXES_PATH,
                    "data_path": BRIGHTEYES_H5_DATA_PATH,
                    "legacy_path": BRIGHTEYES_H5_LEGACY_PATH,
                    "results_path": f"/{self.calibration_key.strip('/')}/results",
                },
            )
            calibration_metadata_group = calibration_group.create_group("metadata")
            self._set_group_attrs(
                calibration_metadata_group,
                {
                    "description": "Normalized metadata for this calibration run.",
                    "source_data_file": str(self.data_path),
                    "source_reference_file": str(self.reference_path),
                    "source_metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                    "source_axes_path": BRIGHTEYES_H5_AXES_PATH,
                    "results_path": f"/{self.calibration_key.strip('/')}/results",
                    "reference_type": self.reference_type,
                    "fit_mode": self.fit_mode,
                    "fit_type": self.fit_type,
                    "calibrated_products_json": "[]",
                    "reference_product_map_json": "{}",
                },
            )
            calibration_axes_group = calibration_group.create_group("axes")
            self._set_group_attrs(
                calibration_axes_group,
                {
                    "description": "Axes used by calibration histograms and per-channel results.",
                    "source_axes_path": BRIGHTEYES_H5_AXES_PATH,
                },
            )
            provenance_group = calibration_group.create_group("provenance")
            data_file_hash_attrs = fingerprint_hash_attributes(
                data_handle, prefix="source_data_file"
            )
            reference_file_hash_attrs = fingerprint_hash_attributes(
                reference_handle,
                prefix="source_reference_file",
            )
            self._set_group_attrs(
                provenance_group,
                {
                    "created_by_package": "brighteyes",
                    "created_by_version": self._package_version(),
                    "created_at_iso8601": self._utc_now(),
                    "source_data_file": str(self.data_path),
                    "source_reference_file": str(self.reference_path),
                    **data_file_hash_attrs,
                    **reference_file_hash_attrs,
                    "output_file": str(output_path),
                    "source_data_format_version": data_handle.attrs.get(
                        "data_format_version", "unknown"
                    ),
                    "source_reference_format_version": reference_handle.attrs.get(
                        "data_format_version", "unknown"
                    ),
                    "payload_group": BRIGHTEYES_H5_DATA_PATH,
                    "metadata_path": f"/{self.calibration_key.strip('/')}/metadata",
                    "source_metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                    "source_axes_path": BRIGHTEYES_H5_AXES_PATH,
                    "legacy_configuration_path": BRIGHTEYES_H5_LEGACY_PATH,
                    "raw_data_values_preserved": True,
                    "data_keys_json": json.dumps(self.data_keys),
                    "reference_keys_json": json.dumps(self.reference_key_map),
                    "tau_ref_input": self._format_tau_ref_input(self.tau_ref),
                    "initial_tau": self.initial_tau,
                    "initial_dT": self.initial_dT,
                    "initial_C": self.initial_C,
                    "force_C_normalized": self.force_C_normalized,
                    "fit_model_name": callable_name(self.model_fn),
                    "fit_parameter_names_json": json.dumps(self.parameter_names),
                    "fit_p0": self.p0,
                    "fit_bounds": self.bounds,
                    "fit_model_kwargs_json": json.dumps(self.model_kwargs, default=str),
                    "fit_amplitude_param": self.amplitude_param,
                    "fit_delay_param": self.delay_param,
                    "fit_lifetime_param": self.lifetime_param,
                    "channel_skew_fit_reference_channel": self.channel_skew_fit_reference_channel,
                    "channel_skew_fit_upsampling": self.channel_skew_fit_upsampling,
                    "channel_skew_fit_apodize": self.channel_skew_fit_apodize,
                },
            )
            inputs_group = calibration_group.create_group("inputs")
            calibration_group.create_group("results")
            self._write_metadata_group(
                provenance_group, "input_data_metadata", data_metadata
            )
            self._write_metadata_group(
                provenance_group, "input_reference_metadata", reference_metadata
            )

            ordered_data_keys = list(self.data_keys)
            primary_positions = [
                index
                for index, key in enumerate(ordered_data_keys)
                if self._calibration_product_name(key) == "spad"
            ]
            if primary_positions:
                ordered_data_keys.insert(0, ordered_data_keys.pop(primary_positions[0]))
            channel_skew_cache: dict[str, dict[str, Any]] = {}
            calibrated_products = []
            reference_product_map = {}
            source_reduction_axes_seen = []

            for data_key in ordered_data_keys:
                reference_key = self.reference_key_map[data_key]
                product_name = self._calibration_product_name(data_key)
                reference_product = self._calibration_product_name(reference_key)
                data_dataset = self._open_dataset(data_handle, data_key)
                reference_dataset = self._open_dataset(reference_handle, reference_key)

                self._validate_dataset_layout(data_dataset, f"data[{data_key}]")
                self._validate_dataset_layout(
                    reference_dataset, f"reference[{reference_key}]"
                )

                if data_dataset.shape[-2] != reference_dataset.shape[-2]:
                    raise ValueError(
                        "data and reference datasets must have the same number of time bins "
                        f"(got {data_dataset.shape[-2]} and {reference_dataset.shape[-2]}) "
                        f"for data key {data_key!r}"
                    )

                channel_indices = self._resolve_channels(
                    self.channels, int(data_dataset.shape[-1])
                )
                reference_channel_map = self._resolve_reference_channel_map(
                    data_dataset, reference_dataset
                )
                if len(channel_indices) == 0:
                    raise ValueError("channels must contain at least one channel index")
                self._validate_channel_skew_configuration(channel_indices, data_key)

                nbin, dt_ns, period_ns, t_ns = self.build_time_axis(
                    data_metadata,
                    nbin=int(data_dataset.shape[-2]),
                    period_ns=self.period_ns,
                )
                laser_frequency_mhz = 1e3 / period_ns
                if "time_ns" not in calibration_axes_group:
                    self._replace_dataset_with_attrs(
                        calibration_axes_group,
                        "time_ns",
                        t_ns,
                        {
                            "axis": "time_bin",
                            "units": "ns",
                            "long_name": "calibration histogram time axis",
                            "time_bins": nbin,
                            "time_bin_ns": dt_ns,
                            "source_time_axis_path": "/raw/axes/digital_time_ns",
                        },
                    )
                self._replace_dataset_with_attrs(
                    calibration_axes_group,
                    f"{product_name}_channel_index",
                    np.asarray(channel_indices, dtype=np.int64),
                    {
                        "axis": "channel",
                        "units": "index",
                        "long_name": f"{product_name} calibrated channel index",
                    },
                )

                source_axes = self._source_axes_for_dataset(data_dataset)
                source_reduction_axes = self._source_reduction_axes_for_dataset(
                    data_dataset
                )
                subpixel_scan_mode = self._subpixel_scan_mode_for_dataset(data_dataset)
                acquisition_mode = (
                    "dfd"
                    if bool(self._metadata_get(data_metadata, "dfd_activate", False))
                    else "normal"
                )
                source_reduction_axes_seen.append(source_reduction_axes)
                if product_name not in calibrated_products:
                    calibrated_products.append(product_name)
                reference_product_map[product_name] = reference_product
                canonical_source_data_path = self._canonical_data_path_for_product(
                    product_name
                )

                target_group = self._get_target_group(calibration_group, product_name)
                self._set_group_attrs(
                    target_group,
                    {
                        "product_name": product_name,
                        "source_data_path": canonical_source_data_path,
                        "source_input_path": data_dataset.name,
                        "source_fifo": self._source_fifo_for_product(product_name),
                        "source_data_key": data_key,
                        "source_axes": source_axes,
                        "source_reduction_axes": source_reduction_axes,
                        "histogram_axes": "time_bin,channel",
                        "time_axis_path": f"/{self.calibration_key.strip('/')}/axes/time_ns",
                        "source_time_axis_path": "/raw/axes/digital_time_ns",
                        "metadata_path": f"/{self.calibration_key.strip('/')}/metadata",
                        "source_metadata_path": BRIGHTEYES_H5_METADATA_PATH,
                        "axes_path": f"/{self.calibration_key.strip('/')}/axes",
                        "source_axes_path": BRIGHTEYES_H5_AXES_PATH,
                        "legacy_path": BRIGHTEYES_H5_LEGACY_PATH,
                        "data_key": data_key,
                        "reference_key": reference_key,
                        "reference_product": reference_product,
                        "reference_type": self.reference_type,
                        "tau_ref_input": self._format_tau_ref_input(self.tau_ref),
                        "fit_mode": self.fit_mode,
                        "fit_type": self.fit_type,
                        "C_ref": self.C_ref,
                        "irf_iterations": self.irf_iterations,
                        "eps": self.eps,
                        "regularization": self.regularization,
                        "clean_irf": self.clean_irf,
                        "irf_corrections_type": self.irf_corrections_type,
                        "initial_tau": self.initial_tau,
                        "initial_dT": self.initial_dT,
                        "initial_C": self.initial_C,
                        "force_C_normalized": self.force_C_normalized,
                        "fit_model_name": callable_name(self.model_fn),
                        "fit_parameter_names": json.dumps(self.parameter_names),
                        "fit_p0": self.p0,
                        "fit_bounds": self.bounds,
                        "fit_model_kwargs": json.dumps(self.model_kwargs, default=str),
                        "fit_amplitude_param": self.amplitude_param,
                        "fit_delay_param": self.delay_param,
                        "fit_lifetime_param": self.lifetime_param,
                        "channel_skew_type": self.channel_skew_type,
                        "channel_skew_source": self._channel_skew_source_attr_value(
                            self.channel_skew_source
                        ),
                        "channel_skew_fit_reference_channel": self.channel_skew_fit_reference_channel,
                        "channel_skew_fit_upsampling": self.channel_skew_fit_upsampling,
                        "channel_skew_fit_apodize": self.channel_skew_fit_apodize,
                        "time_bins": nbin,
                        "time_bin_ns": dt_ns,
                        "laser_period_ns": period_ns,
                        "laser_frequency_mhz": laser_frequency_mhz,
                        "channel_count": int(data_dataset.shape[-1]),
                        "channel_count_calibrated": len(channel_indices),
                        "data_shape": list(data_dataset.shape),
                        "reference_shape": list(reference_dataset.shape),
                        "channel_axis": -1,
                        "stacked_histogram_layout": "(t, ch)",
                        "residual_error_metric": "rmse_normalized_histograms",
                        "acquisition_mode": acquisition_mode,
                        "subpixel_scan_mode": subpixel_scan_mode,
                    },
                )
                reference_fingerprint = self._sum_dataset_over_non_channel_axes(
                    reference_dataset
                )

                stacked_channel_index = []
                stacked_reference_mask = []
                stacked_amplitude = []
                stacked_amplitude_err = []
                stacked_tau_ns = []
                stacked_tau_err_ns = []
                stacked_tau_reference_ns = []
                stacked_fitted_delay_bins = []
                stacked_fitted_delay_ns = []
                stacked_fitted_delay_err_bins = []
                stacked_fitted_delay_err_ns = []
                stacked_residual_error = []
                stacked_irf_type = []
                stacked_measured_trace = []
                stacked_irf_trace = []
                stacked_fitted_trace = []
                stacked_reference_trace = []
                stacked_parameters = []
                stacked_parameter_errors = []
                stacked_covariance = []

                for channel_index in channel_indices:
                    reference_channel_for_fit = reference_channel_map[channel_index]
                    measured_trace_histogram = self._sum_histogram_for_channel(
                        data_dataset, channel_index
                    )
                    reference_trace_histogram = self._sum_histogram_for_channel(
                        reference_dataset,
                        reference_channel_for_fit,
                    )
                    data_sum = float(np.sum(measured_trace_histogram))
                    reference_sum = float(np.sum(reference_trace_histogram))

                    if not np.isfinite(data_sum) or data_sum <= 0:
                        warnings.warn(
                            (
                                f"Skipping calibration for data key {data_key!r}, channel {channel_index}: "
                                "data histogram has a non-positive or non-finite sum"
                            ),
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        fit_payload = self._empty_fit_payload(
                            nbin=nbin,
                            reference_type=self.reference_type,
                            measured_trace_histogram=measured_trace_histogram,
                            reference_trace_histogram=reference_trace_histogram,
                            irf_type="skipped_zero_sum_data",
                            parameter_names=self.parameter_names,
                        )
                    elif not np.isfinite(reference_sum) or reference_sum <= 0:
                        warnings.warn(
                            (
                                f"Skipping calibration for data key {data_key!r}, channel {channel_index}: "
                                f"reference channel {reference_channel_for_fit} histogram has a non-positive "
                                "or non-finite sum"
                            ),
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        fit_payload = self._empty_fit_payload(
                            nbin=nbin,
                            reference_type=self.reference_type,
                            measured_trace_histogram=measured_trace_histogram,
                            reference_trace_histogram=reference_trace_histogram,
                            irf_type="skipped_zero_sum_reference",
                            parameter_names=self.parameter_names,
                        )
                    else:
                        fit_kwargs = {
                            "t": t_ns,
                            "data": measured_trace_histogram,
                            "period": period_ns,
                            "C_ref": self.C_ref,
                            "irf_output": "original",
                            "shift_output": "ref"
                            if self.reference_type == "ref"
                            else None,
                            "fit_type": self.fit_type,
                            "mode": self.fit_mode,
                            "initial_tau": self.initial_tau,
                            "initial_dT": self.initial_dT,
                            "initial_C": self.initial_C,
                            "force_C_normalized": self.force_C_normalized,
                            "model_fn": self.model_fn,
                            "p0": self.p0,
                            "bounds": self.bounds,
                            "parameter_names": self.parameter_names,
                            "model_kwargs": self.model_kwargs,
                            "amplitude_param": self.amplitude_param,
                            "delay_param": self.delay_param,
                            "lifetime_param": self.lifetime_param,
                            "irf_iterations": self.irf_iterations,
                            "eps": self.eps,
                            "regularization": self.regularization,
                        }
                        if self.reference_type == "ref":
                            fit_kwargs["ref"] = reference_trace_histogram
                            fit_kwargs["tau_ref"] = self.tau_ref
                        else:
                            fit_kwargs["irf"] = reference_trace_histogram

                        try:
                            fit_result = fit_decay(**fit_kwargs)
                            irf_trace = np.asarray(fit_result["irf"], dtype=float)
                            fitted_trace = np.asarray(fit_result["fit"], dtype=float)
                            parameter_errors = self._parameter_error_payload(
                                fit_result["cov"],
                                dt_ns,
                                parameter_names=fit_result["parameter_names"],
                                amplitude_param=self.amplitude_param,
                                delay_param=self.delay_param,
                                lifetime_param=self.lifetime_param,
                            )
                            fit_payload = {
                                "amplitude": float(fit_result["C"]),
                                "amplitude_err": float(
                                    parameter_errors["amplitude_err"]
                                ),
                                "tau_ns": float(fit_result["tau"]),
                                "tau_err_ns": float(parameter_errors["tau_err_ns"]),
                                "tau_reference_ns": (
                                    np.nan
                                    if fit_result["tau_ref"] is None
                                    else float(fit_result["tau_ref"])
                                ),
                                "fitted_delay_bins": float(fit_result["dT"]),
                                "fitted_delay_ns": float(fit_result["dT_ns"]),
                                "fitted_delay_err_bins": float(
                                    parameter_errors["fitted_delay_err_bins"]
                                ),
                                "fitted_delay_err_ns": float(
                                    parameter_errors["fitted_delay_err_ns"]
                                ),
                                "residual_error": float(
                                    self._residual_error(
                                        measured_trace_histogram, fitted_trace
                                    )
                                ),
                                "measured_trace": np.asarray(
                                    measured_trace_histogram, dtype=float
                                ),
                                "reference_trace": np.asarray(
                                    reference_trace_histogram, dtype=float
                                ),
                                "irf_trace": np.asarray(irf_trace, dtype=float),
                                "fitted_trace": fitted_trace,
                                "parameters": np.asarray(
                                    fit_result["param_values"],
                                    dtype=float,
                                ),
                                "parameter_errors": np.asarray(
                                    fit_result["param_errors"],
                                    dtype=float,
                                ),
                                "covariance": np.asarray(
                                    fit_result["cov"],
                                    dtype=float,
                                ),
                                "irf_type": str(fit_result["irf_source"]),
                            }
                        # one channel's failed fit is warned about, not fatal
                        except Exception as exc:  # noqa: BLE001
                            warnings.warn(
                                (
                                    f"Calibration fit failed for data key {data_key!r}, channel "
                                    f"{channel_index}: {exc}"
                                ),
                                RuntimeWarning,
                                stacklevel=2,
                            )
                            fit_payload = self._empty_fit_payload(
                                nbin=nbin,
                                reference_type=self.reference_type,
                                measured_trace_histogram=measured_trace_histogram,
                                reference_trace_histogram=reference_trace_histogram,
                                irf_type="fit_failed",
                                parameter_names=self.parameter_names,
                            )

                    stacked_channel_index.append(channel_index)
                    stacked_reference_mask.append(reference_channel_for_fit)
                    stacked_amplitude.append(float(fit_payload["amplitude"]))
                    stacked_amplitude_err.append(float(fit_payload["amplitude_err"]))
                    stacked_tau_ns.append(float(fit_payload["tau_ns"]))
                    stacked_tau_err_ns.append(float(fit_payload["tau_err_ns"]))
                    stacked_tau_reference_ns.append(
                        float(fit_payload["tau_reference_ns"])
                    )
                    stacked_fitted_delay_bins.append(
                        float(fit_payload["fitted_delay_bins"])
                    )
                    stacked_fitted_delay_ns.append(
                        float(fit_payload["fitted_delay_ns"])
                    )
                    stacked_fitted_delay_err_bins.append(
                        float(fit_payload["fitted_delay_err_bins"])
                    )
                    stacked_fitted_delay_err_ns.append(
                        float(fit_payload["fitted_delay_err_ns"])
                    )
                    stacked_residual_error.append(float(fit_payload["residual_error"]))
                    stacked_irf_type.append(str(fit_payload["irf_type"]))
                    stacked_measured_trace.append(
                        np.asarray(fit_payload["measured_trace"], dtype=float)
                    )
                    stacked_reference_trace.append(
                        np.asarray(fit_payload["reference_trace"], dtype=float)
                    )
                    stacked_irf_trace.append(
                        np.asarray(fit_payload["irf_trace"], dtype=float)
                    )
                    stacked_fitted_trace.append(
                        np.asarray(fit_payload["fitted_trace"], dtype=float)
                    )
                    stacked_parameters.append(
                        np.asarray(fit_payload["parameters"], dtype=float)
                    )
                    stacked_parameter_errors.append(
                        np.asarray(fit_payload["parameter_errors"], dtype=float)
                    )
                    stacked_covariance.append(
                        np.asarray(fit_payload["covariance"], dtype=float)
                    )
                channel_index_array = np.asarray(stacked_channel_index, dtype=int)
                reference_mask_array = np.asarray(
                    stacked_reference_mask,
                    dtype=int,
                )
                reference_fingerprint_for_output_channels = reference_fingerprint[
                    reference_mask_array
                ]
                amplitude_array = np.asarray(stacked_amplitude, dtype=float)
                amplitude_err_array = np.asarray(stacked_amplitude_err, dtype=float)
                tau_ns_array = np.asarray(stacked_tau_ns, dtype=float)
                tau_err_ns_array = np.asarray(stacked_tau_err_ns, dtype=float)
                tau_reference_ns_array = np.asarray(
                    stacked_tau_reference_ns, dtype=float
                )
                fitted_delay_bins_array = np.asarray(
                    stacked_fitted_delay_bins,
                    dtype=float,
                )
                fitted_delay_ns_array = np.asarray(
                    stacked_fitted_delay_ns,
                    dtype=float,
                )
                delay_correction_bins_array = self._compute_irf_correction_delays(
                    fitted_delay_bins_array,
                    self.irf_corrections_type,
                    data_key,
                )
                delay_correction_ns_array = delay_correction_bins_array * float(dt_ns)
                fitted_delay_err_bins_array = np.asarray(
                    stacked_fitted_delay_err_bins,
                    dtype=float,
                )
                fitted_delay_err_ns_array = np.asarray(
                    stacked_fitted_delay_err_ns,
                    dtype=float,
                )
                residual_error_array = np.asarray(stacked_residual_error, dtype=float)
                measured_trace_stack = np.stack(stacked_measured_trace, axis=-1)
                irf_trace_stack = np.stack(stacked_irf_trace, axis=-1)
                aligned_irf_trace_stack = self._realign_histogram_stack(
                    irf_trace_stack,
                    delay_correction_bins_array,
                    "aligned/irf_trace",
                )
                if self.clean_irf and self.reference_type == "irf":
                    aligned_irf_trace_stack = clean_irf(
                        aligned_irf_trace_stack,
                        threshold=0.3,
                        window=2.0 / dt_ns,
                        time_axis=0,
                        normalize=True,
                    )
                aligned_irf_trace_stack = self._normalize_stack_to_fingerprint(
                    aligned_irf_trace_stack,
                    reference_fingerprint_for_output_channels,
                )
                fitted_trace_stack = np.stack(stacked_fitted_trace, axis=-1)
                parameters_array = np.stack(stacked_parameters, axis=0)
                parameter_errors_array = np.stack(stacked_parameter_errors, axis=0)
                covariance_array = np.stack(stacked_covariance, axis=0)
                reference_trace_stack = np.stack(stacked_reference_trace, axis=-1)

                if product_name in inputs_group:
                    del inputs_group[product_name]
                input_product_group = inputs_group.create_group(product_name)
                self._replace_dataset_with_attrs(
                    input_product_group,
                    "data_histogram",
                    measured_trace_stack,
                    {
                        "source_data_path": canonical_source_data_path,
                        "source_input_path": data_dataset.name,
                        "reduction_axes": source_reduction_axes,
                        "axes": "time_bin,channel",
                    },
                )
                self._replace_dataset_with_attrs(
                    input_product_group,
                    "reference_histogram",
                    reference_trace_stack,
                    {
                        "source_reference_path": reference_dataset.name,
                        "axes": "time_bin,channel",
                    },
                )
                self._replace_dataset(
                    input_product_group, "reference_fingerprint", reference_fingerprint
                )

                channels_group = target_group.create_group("channels")
                timing_group = target_group.create_group("timing")
                fit_group = target_group.create_group("fit")
                aligned_group = target_group.create_group("aligned")

                self._replace_dataset(channels_group, "index", channel_index_array)
                self._replace_dataset(
                    channels_group,
                    "reference_mask",
                    reference_mask_array,
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "measured_trace",
                    measured_trace_stack,
                    {
                        "axes": "time_bin,channel",
                        "reduction_axes": source_reduction_axes,
                    },
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "reference_trace",
                    reference_trace_stack,
                    {"axes": "time_bin,channel"},
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "irf_trace",
                    irf_trace_stack,
                    {"axes": "time_bin,channel"},
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "fitted_trace",
                    fitted_trace_stack,
                    {"axes": "time_bin,channel"},
                )
                self._replace_dataset(fit_group, "amplitude", amplitude_array)
                self._replace_dataset(fit_group, "amplitude_err", amplitude_err_array)
                self._replace_dataset_with_attrs(
                    fit_group, "tau_ns", tau_ns_array, {"units": "ns"}
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "tau_err_ns",
                    tau_err_ns_array,
                    {"units": "ns"},
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "tau_reference_ns",
                    tau_reference_ns_array,
                    {"units": "ns"},
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "fitted_delay_bins",
                    fitted_delay_bins_array,
                    {"units": "bins"},
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "fitted_delay_ns",
                    fitted_delay_ns_array,
                    {"units": "ns"},
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "fitted_delay_err_bins",
                    fitted_delay_err_bins_array,
                    {"units": "bins"},
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "fitted_delay_err_ns",
                    fitted_delay_err_ns_array,
                    {"units": "ns"},
                )
                self._replace_dataset_with_attrs(
                    timing_group,
                    "delay_correction_bins",
                    delay_correction_bins_array,
                    {"units": "bins"},
                )
                self._replace_dataset_with_attrs(
                    timing_group,
                    "delay_correction_ns",
                    delay_correction_ns_array,
                    {"units": "ns"},
                )
                self._replace_dataset_with_attrs(
                    timing_group,
                    "delay_correction_err_bins",
                    fitted_delay_err_bins_array,
                    {"units": "bins"},
                )
                self._replace_dataset_with_attrs(
                    timing_group,
                    "delay_correction_err_ns",
                    fitted_delay_err_ns_array,
                    {"units": "ns"},
                )
                self._replace_dataset_with_attrs(
                    fit_group,
                    "residual_error",
                    residual_error_array,
                    {"metric": "rmse_normalized_histograms"},
                )
                string_dtype = h5py.string_dtype(encoding="utf-8")
                fit_group.create_dataset(
                    "parameter_names",
                    data=np.asarray(self.parameter_names, dtype=object),
                    dtype=string_dtype,
                )
                self._replace_dataset(fit_group, "parameters", parameters_array)
                self._replace_dataset(
                    fit_group, "parameter_errors", parameter_errors_array
                )
                self._replace_dataset(fit_group, "covariance", covariance_array)
                self._replace_dataset(
                    aligned_group,
                    "irf_trace",
                    aligned_irf_trace_stack,
                )

                channel_skew_sources = {
                    "data": measured_trace_stack,
                    "irf": aligned_irf_trace_stack,
                }
                if self.reference_type == "ref":
                    aligned_reference_trace_stack = self._realign_histogram_stack(
                        reference_trace_stack,
                        delay_correction_bins_array,
                        "aligned/reference_trace",
                    )
                    aligned_reference_trace_stack = (
                        self._normalize_stack_to_fingerprint(
                            aligned_reference_trace_stack,
                            reference_fingerprint_for_output_channels,
                        )
                    )
                    self._replace_dataset(
                        aligned_group,
                        "reference_trace",
                        aligned_reference_trace_stack,
                    )
                    channel_skew_sources["ref"] = aligned_reference_trace_stack

                (
                    channel_skew,
                    channel_skew_err,
                    channel_skew_reference_info,
                ) = self._compute_channel_skew(
                    channel_index_array,
                    channel_skew_sources,
                    data_key,
                    channel_skew_cache,
                )
                target_group.attrs["channel_skew_fit_reference_data_key"] = str(
                    channel_skew_reference_info["reference_data_key"]
                )
                target_group.attrs["channel_skew_fit_reference_channel_resolved"] = (
                    channel_skew_reference_info["reference_channel_resolved"]
                )
                target_group.attrs["channel_skew_fit_reference_position"] = (
                    channel_skew_reference_info["reference_position"]
                )
                channel_skew = np.asarray(channel_skew, dtype=float)
                channel_skew_err = np.asarray(channel_skew_err, dtype=float)
                self._replace_dataset_with_attrs(
                    timing_group,
                    "channel_skew_bins",
                    channel_skew,
                    {"units": "bins"},
                )
                self._replace_dataset_with_attrs(
                    timing_group,
                    "channel_skew_err_bins",
                    channel_skew_err,
                    {"units": "bins"},
                )
                ext_data = channel_skew_reference_info.get("ext_data")
                if ext_data is not None:
                    self._replace_dataset(
                        timing_group,
                        "channel_skew_external",
                        np.asarray(ext_data, dtype=float),
                    )
                fit_group.create_dataset(
                    "irf_type",
                    data=np.asarray(stacked_irf_type, dtype=object),
                    dtype=string_dtype,
                )

                target_group.attrs["calibration_group_layout"] = "results_by_product"
                channel_skew_cache_entry = {
                    "channel_index": channel_index_array.copy(),
                    "sources": {
                        key: np.asarray(value, dtype=float).copy()
                        for key, value in channel_skew_sources.items()
                    },
                }
                channel_skew_cache[data_key] = channel_skew_cache_entry
                channel_skew_cache[product_name] = channel_skew_cache_entry

            calibration_group.attrs["calibrated_products_json"] = json.dumps(
                calibrated_products
            )
            calibration_group.attrs["reference_product_map_json"] = json.dumps(
                reference_product_map
            )
            calibration_metadata_group.attrs["calibrated_products_json"] = json.dumps(
                calibrated_products
            )
            calibration_metadata_group.attrs["reference_product_map_json"] = json.dumps(
                reference_product_map
            )
            unique_reduction_axes = list(dict.fromkeys(source_reduction_axes_seen))
            calibration_group.attrs["source_reduction_axes"] = (
                unique_reduction_axes[0]
                if len(unique_reduction_axes) == 1
                else json.dumps(unique_reduction_axes)
            )
            calibration_metadata_group.attrs["source_reduction_axes"] = (
                calibration_group.attrs["source_reduction_axes"]
            )

        if self.create_output:
            output_options = dict(self.output_options)
            output_options.pop("output_path", None)
            output_options["in_place"] = True
            output_options.setdefault("overwrite", self.overwrite)
            OutputBuilder(output_path, **output_options).build()

        return str(output_path)


def calibrate_file(
    data_path: str | PathLike[Any],
    reference_path: str | PathLike[Any],
    data_key: str | Path | Iterable[str] | None = DEFAULT_DATA_KEY,
    reference_key: str
    | Path
    | Iterable[str]
    | dict[str, Any]
    | None = DEFAULT_REFERENCE_KEY,
    reference_type: str = DEFAULT_REFERENCE_TYPE,
    tau_ref: SupportsFloat | str | None = DEFAULT_TAU_REF,
    fit_mode: str = DEFAULT_FIT_MODE,
    fit_type: str = DEFAULT_FIT_TYPE,
    C_ref: SupportsFloat = DEFAULT_C_REF,
    irf_iterations: int = DEFAULT_IRF_ITERATIONS,
    regularization: int = DEFAULT_REGULARIZATION,
    clean_irf: bool = DEFAULT_CLEAN_IRF,
    irf_corrections_type: str = DEFAULT_IRF_CORRECTIONS_TYPE,
    channel_skew_type: str = DEFAULT_CHANNEL_SKEW_TYPE,
    channel_skew_source: str | np.ndarray = DEFAULT_CHANNEL_SKEW_SOURCE,
    channel_skew_fit_reference_channel: int = DEFAULT_CHANNEL_SKEW_FIT_REFERENCE_CHANNEL,
    channel_skew_fit_upsampling: int = DEFAULT_CHANNEL_SKEW_FIT_UPSAMPLING,
    channel_skew_fit_apodize: bool = DEFAULT_CHANNEL_SKEW_FIT_APODIZE,
    overwrite: bool = DEFAULT_OVERWRITE,
    model_fn: Callable[..., Any] | None = None,
    p0: Any = None,
    bounds: Any = None,
    parameter_names: Iterable[str] | None = None,
    param_names: Iterable[str] | None = None,
    model_kwargs: Mapping[str, Any] | None = None,
    amplitude_param: str = "C",
    delay_param: str = "dT",
    lifetime_param: str = "tau",
    create_output: bool = True,
    output_options: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> str:
    """
    Calibrate an HDF5 FLIM file against a reference file.

    This is a convenience wrapper around
    [`Calibrator`][brighteyes.calibration.Calibrator] that exposes the most
    commonly used calibration parameters directly and forwards any extra
    keyword arguments to the class constructor.

    Parameters
    ----------
    data_path : str or path-like
        HDF5 file containing the data to calibrate.
    reference_path : str or path-like
        HDF5 file containing the reference histogram or IRF source.
    data_key : str or iterable of str, default ``("data", "data_channels_extra")``
        Dataset key or keys to calibrate from ``data_path``.
    reference_key : None, str or iterable of str or dict, default ``None``
        Dataset key or keys to read from ``reference_path``. When ``None``,
        each entry in ``data_key`` is matched to the same key name in the
        reference file. A dict can also be used to map each data key to a
        different reference key.
    reference_type : {"ref", "irf"}, default ``"ref"``
        Type of reference input used during calibration.
    tau_ref : float or None, default ``None``
        Reference lifetime in ns. If ``None``, it is estimated from the
        reference data when needed.
    fit_mode : str, default ``"model_shift"``
        Fitting mode forwarded to the alignment routines.
    fit_type : {"likelihood", "curve_fit_circular", "curve_fit"}, default ``"likelihood"``
        Fitting backend forwarded to the alignment routines.
    C_ref : float, default ``1.0``
        Reference amplitude scaling factor.
    irf_iterations : int, default ``300``
        Number of iterations used when estimating the IRF.
    regularization : int, default ``0``
        Regularization strength used during IRF estimation.
    clean_irf : bool, default ``False``
        If ``True`` and ``reference_type="irf"``, apply
        [`clean_irf`][brighteyes.calibration.clean_irf] to the aligned IRF
        stack using the historical notebook settings before it is rescaled
        for output.
    irf_corrections_type : {"median", "single_ch"}, default ``"median"``
        Strategy used to choose the delay applied to the aligned IRF/reference
        stacks. Median mode stores the raw fitted per-channel delay separately
        from the correction delay actually used.
    channel_skew_type : {"phase_cross_correlation"}, default ``"phase_cross_correlation"``
        Strategy used to generate ``channel_skew`` outputs. Only
        ``"phase_cross_correlation"`` is currently supported.
    channel_skew_source : {"ref", "irf", "data", "metadata"} or numpy.ndarray, default ``"ref"``
        Input used for channel-skew generation. String values select a
        calibration histogram, while a 1D NumPy array forces the final
        ``channel_skew`` values directly. When the ``data`` key is
        present, non-``data`` groups are anchored by default to the selected
        reference channel from the ``data`` group. ``"metadata"`` is reserved
        and currently raises ``NotImplementedError``. If a NumPy array is
        supplied, the stored HDF5 attribute value becomes ``"ext"`` and the
        input vector is also written to ``timing/channel_skew_external``.
    channel_skew_fit_reference_channel : int, default ``12``
        Reference channel index used when computing channel skew with the local
        estimator. When the default value ``12`` is not present, the
        middle calibrated channel is used automatically.
    channel_skew_fit_upsampling : int, default ``10``
        Upsampling factor forwarded to the local channel-skew estimator.
    channel_skew_fit_apodize : bool, default ``False``
        Apodization flag forwarded to the local channel-skew estimator.
    overwrite : bool, default ``True``
        If ``True``, overwrite an existing output file.
    model_fn, p0, bounds, parameter_names, model_kwargs : optional
        Optional custom full-model fit configuration. ``model_fn`` receives
        ``(t, irf, period, *params)`` and returns the fitted histogram.
    create_output : bool, default ``True``
        If ``True``, build the ``/output`` analysis group in the calibrated
        file after calibration is complete.
    output_options : dict or None, default ``None``
        Optional keyword arguments forwarded to
        [`OutputBuilder`][brighteyes.io.OutputBuilder]. The output builder
        always writes in place to the calibrated file; any nested
        ``output_path`` option is ignored.
    **kwargs
        Additional keyword arguments forwarded to
        [`Calibrator`][brighteyes.calibration.Calibrator], including
        ``output_path=None``, ``channels=None``, ``calibration_key="calibration"``,
        ``period_ns=None``, ``initial_tau=None``, ``initial_dT=None``,
        ``initial_C=None``, ``force_C_normalized=False``, and ``eps=1e-8``.

    Returns
    -------
    str
        Path to the calibrated output HDF5 file. Each calibrated product is
        written under ``<calibration_key>/results/<product>/``.
    """
    if param_names is not None:
        if parameter_names is not None and list(parameter_names) != list(param_names):
            raise ValueError("parameter_names and param_names cannot disagree")
        parameter_names = param_names

    return Calibrator(
        data_path,
        reference_path,
        data_key=data_key,
        reference_key=reference_key,
        reference_type=reference_type,
        tau_ref=tau_ref,
        fit_mode=fit_mode,
        fit_type=fit_type,
        C_ref=C_ref,
        irf_iterations=irf_iterations,
        regularization=regularization,
        clean_irf=clean_irf,
        irf_corrections_type=irf_corrections_type,
        channel_skew_type=channel_skew_type,
        channel_skew_source=channel_skew_source,
        channel_skew_fit_reference_channel=channel_skew_fit_reference_channel,
        channel_skew_fit_upsampling=channel_skew_fit_upsampling,
        channel_skew_fit_apodize=channel_skew_fit_apodize,
        overwrite=overwrite,
        model_fn=model_fn,
        p0=p0,
        bounds=bounds,
        parameter_names=parameter_names,
        model_kwargs=model_kwargs,
        amplitude_param=amplitude_param,
        delay_param=delay_param,
        lifetime_param=lifetime_param,
        create_output=create_output,
        output_options=output_options,
        **kwargs,
    ).calibrate()
