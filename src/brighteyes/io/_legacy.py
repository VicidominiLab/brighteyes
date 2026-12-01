# Origin: VicidominiLab/BrightEyes-MCS-Reader, src/brighteyes_mcs_reader/reader_legacy.py at 8b81d62.
# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, Istituto Italiano di Tecnologia. See LICENSE-mcs-reader.
"""Legacy reader helpers for BrightEyes MCS HDF5 files."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable
    from os import PathLike


DATASET_KEY_ALIASES = {
    "data": ("raw/spad", "data"),
    "spad": ("raw/spad", "data"),
    "raw/spad": ("raw/spad",),
    "data_channels_extra": ("raw/aux", "data_channels_extra"),
    "aux": ("raw/aux", "data_channels_extra"),
    "raw/aux": ("raw/aux",),
    "data_analog": ("raw/analog", "data_analog"),
    "analog": ("raw/analog", "data_analog"),
    "raw/analog": ("raw/analog",),
}


def _attrs_for_first_group(h5_file: h5py.File, paths: Iterable[str]) -> Any:
    for path in paths:
        key = str(path).strip("/")
        if key in h5_file and isinstance(h5_file[key], h5py.Group):
            return h5_file[key].attrs
    return {}


def _get_attr(attrs: Any, key: str, default: Any = None) -> Any:
    try:
        return attrs.get(key, default)
    except AttributeError:
        return default


def _get_attr_any(attrs: Any, keys: Iterable[str], default: Any = None) -> Any:
    for key in keys:
        value = _get_attr(attrs, key, None)
        if value is not None:
            return value
    return default


def _as_float(value: Any, default: float = np.nan) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def _calibrated_offset_um(attrs: Any, axis: str, calibration_um_per_v: Any) -> Any:
    offset_um = _as_float(_get_attr(attrs, f"offset_{axis}_um", np.nan))
    if np.isfinite(offset_um):
        return offset_um

    offset_v = _as_float(_get_attr(attrs, f"offset_{axis}", np.nan))
    if np.isfinite(offset_v) and np.isfinite(calibration_um_per_v):
        return offset_v * calibration_um_per_v
    return np.nan


def _spacing_from_range(range_um: object, count: object) -> float:
    range_um = _as_float(range_um, np.nan)
    count = _as_float(count, np.nan)
    if not np.isfinite(range_um) or not np.isfinite(count) or count <= 0:
        return np.nan
    if count == 1:
        return 0.0
    return range_um / (count - 1)


def _resolve_dataset(h5_file: h5py.File, key: object) -> h5py.Dataset:
    candidates = DATASET_KEY_ALIASES.get(str(key).strip("/"), (str(key).strip("/"),))
    for candidate in candidates:
        if candidate in h5_file and isinstance(h5_file[candidate], h5py.Dataset):
            return h5_file[candidate]
    tried = ", ".join(candidates)
    raise KeyError(f"could not find dataset {key!r}; tried {tried}")


@dataclass
class MCSMetadata:
    """Metadata read from a BrightEyes MCS HDF5 file.

    The fields hold the values stored in the file, with NaN for a number the
    file does not record. The properties derive the timing and pixel sizes
    from them. The DFD laser frequency and bin count come from the file's
    timing metadata when it records them, and otherwise from the bitfile name
    the first time either is read.
    """

    version: Any = "unknown"
    comment: Any = ""
    calib_x: Any = np.nan
    calib_y: Any = np.nan
    calib_z: Any = np.nan
    rangex: Any = np.nan
    rangey: Any = np.nan
    rangez: Any = np.nan
    offset_x_um: Any = np.nan
    offset_y_um: Any = np.nan
    offset_z_um: Any = np.nan
    pixel_size_x_um: Any = np.nan
    pixel_size_y_um: Any = np.nan
    pixel_size_z_um: Any = np.nan
    nbin: Any = np.nan
    dt: Any = np.nan
    nx: Any = np.nan
    ny: Any = np.nan
    nz: Any = np.nan
    nrep: Any = np.nan
    bitfile: Any = ""
    time_bin_ns: Any = np.nan
    pixel_dwell_time_us: Any = np.nan
    pixel_dwell_time_ns: Any = np.nan
    # a factory makes __init__ set these in field order, which __str__ prints
    _dfd_metadata_loaded: bool | np.bool_ = field(
        default_factory=lambda: False, init=False, repr=False, compare=False
    )
    _dfd_freq: Any = field(
        default_factory=lambda: None, init=False, repr=False, compare=False
    )
    _dfd_nbins: Any = field(
        default_factory=lambda: None, init=False, repr=False, compare=False
    )
    dfd_activate: Any = False
    dfd_active: Any = False
    dfd_trigger_selector: Any = -1
    dfd_laser_sync_debug: Any = False

    def __str__(self) -> str:
        """Return one line per field, its name padded to 14 characters."""
        return "\n".join(
            name + " " * (14 - len(name)) + str(value)
            for name, value in vars(self).items()
        )

    @property
    def pixel_dwell_time(self) -> Any:
        """Pixel dwell time in microseconds."""
        value = _as_float(self.pixel_dwell_time_us, np.nan)
        if np.isfinite(value):
            return value
        return self.dt * self.nbin

    @property
    def frame_time(self) -> Any:
        """Frame duration in seconds."""
        return self.pixel_dwell_time * self.nx * self.ny / 1e6

    @property
    def frame_rate(self) -> Any:
        """Frame rate in hertz."""
        return 1 / self.frame_time

    @property
    def dx(self) -> float:
        """Pixel size along x in micrometers."""
        value = _as_float(self.pixel_size_x_um, np.nan)
        if np.isfinite(value):
            return value
        return _spacing_from_range(self.rangex, self.nx)

    @property
    def dy(self) -> float:
        """Pixel size along y in micrometers."""
        value = _as_float(self.pixel_size_y_um, np.nan)
        if np.isfinite(value):
            return value
        return _spacing_from_range(self.rangey, self.ny)

    @property
    def dz(self) -> float:
        """Pixel size along z in micrometers."""
        value = _as_float(self.pixel_size_z_um, np.nan)
        if np.isfinite(value):
            return value
        return _spacing_from_range(self.rangez, self.nz)

    @property
    def pixel_sizes(self) -> list[float]:
        """Pixel sizes in z, y, x order."""
        return [self.dz, self.dy, self.dx]

    @property
    def microimage_count(self) -> Any:
        """Total number of microimages read during the measurement."""
        return self.nx * self.ny * self.nz * self.nrep * self.nbin

    @property
    def word_count(self) -> Any:
        """Total number of transferred words."""
        return 2 * self.microimage_count

    @property
    def duration(self) -> Any:
        """Measurement duration in seconds."""
        return self.microimage_count * self.dt * 1e-6

    def _load_dfd_metadata_from_bitfile_name(self) -> None:
        if self._dfd_metadata_loaded:
            return

        self._dfd_metadata_loaded = True
        self._dfd_freq, self._dfd_nbins = self.parse_dfd_metadata_from_bitfile_name(
            self.bitfile
        )

    @property
    def dfd_frequency(self) -> Any:
        """DFD laser cycle frequency in MHz when it can be inferred."""
        self._load_dfd_metadata_from_bitfile_name()
        return self._dfd_freq

    @property
    def dfd_bin_count(self) -> Any:
        """DFD histogram bin count when it can be inferred."""
        self._load_dfd_metadata_from_bitfile_name()
        return self._dfd_nbins

    @staticmethod
    def parse_dfd_metadata_from_bitfile_name(
        bitfile: object = "", default_cycle_mhz: float = 40
    ) -> tuple[float, int | None]:
        """Infer DFD metadata from a bitfile name token like `40M91`."""
        filename = str(bitfile).replace("\\", "/").split("/")[-1]
        match = re.search(r"(?P<cycle>\d+)M(?P<bins>\d+)", filename, re.IGNORECASE)
        if not match:
            _warn_dfd_metadata_fallback(filename, default_cycle_mhz)
            return default_cycle_mhz, None

        parsed_cycle_mhz = int(match.group("cycle"))
        parsed_bins = int(match.group("bins"))
        if not (3 < parsed_cycle_mhz < 100 and 3 < parsed_bins < 1000):
            _warn_dfd_metadata_fallback(filename, default_cycle_mhz)
            return default_cycle_mhz, None

        return parsed_cycle_mhz, parsed_bins


def _read_metadata(h5_file: h5py.File) -> MCSMetadata:
    normalized = _attrs_for_first_group(h5_file, ("raw/metadata",))
    scan = _attrs_for_first_group(h5_file, ("raw/metadata/acquisition/scan",))
    timing = _attrs_for_first_group(h5_file, ("raw/metadata/acquisition/timing",))
    gui = _attrs_for_first_group(
        h5_file,
        ("configurationGUI", "raw/legacy/configurationGUI"),
    )
    fpga = _attrs_for_first_group(
        h5_file,
        ("configurationFPGA", "raw/legacy/configurationFPGA"),
    )

    calib_x = _get_attr(gui, "calib_x", np.nan)
    calib_y = _get_attr(gui, "calib_y", np.nan)
    calib_z = _get_attr(gui, "calib_z", np.nan)
    dfd_activate = _get_attr_any(
        normalized,
        ("dfd_active", "dfd_activate"),
        _get_attr(timing, "dfd_active", _get_attr(fpga, "DFD_Activate", False)),
    )
    metadata = MCSMetadata(
        version=h5_file.attrs.get("data_format_version", "unknown"),
        comment=h5_file.attrs.get("comment", ""),
        calib_x=calib_x,
        calib_y=calib_y,
        calib_z=calib_z,
        rangex=_get_attr_any(
            normalized,
            ("range_x_um",),
            _get_attr(scan, "range_x_um", _get_attr(gui, "range_x", np.nan)),
        ),
        rangey=_get_attr_any(
            normalized,
            ("range_y_um",),
            _get_attr(scan, "range_y_um", _get_attr(gui, "range_y", np.nan)),
        ),
        rangez=_get_attr_any(
            normalized,
            ("range_z_um",),
            _get_attr(scan, "range_z_um", _get_attr(gui, "range_z", np.nan)),
        ),
        offset_x_um=_get_attr_any(
            normalized,
            ("offset_x_um",),
            _get_attr(scan, "offset_x_um", _calibrated_offset_um(gui, "x", calib_x)),
        ),
        offset_y_um=_get_attr_any(
            normalized,
            ("offset_y_um",),
            _get_attr(scan, "offset_y_um", _calibrated_offset_um(gui, "y", calib_y)),
        ),
        offset_z_um=_get_attr_any(
            normalized,
            ("offset_z_um",),
            _get_attr(scan, "offset_z_um", _calibrated_offset_um(gui, "z", calib_z)),
        ),
        pixel_size_x_um=_get_attr(
            normalized, "pixel_size_x_um", _get_attr(scan, "pixel_size_x_um", np.nan)
        ),
        pixel_size_y_um=_get_attr(
            normalized, "pixel_size_y_um", _get_attr(scan, "pixel_size_y_um", np.nan)
        ),
        pixel_size_z_um=_get_attr(
            normalized, "pixel_size_z_um", _get_attr(scan, "pixel_size_z_um", np.nan)
        ),
        nbin=_get_attr_any(
            normalized,
            ("time_bins", "digital_time_bins", "digital_timebins"),
            _get_attr_any(
                timing,
                ("time_bins", "digital_time_bins", "digital_timebins"),
                _get_attr(gui, "timebin_per_pixel", np.nan),
            ),
        ),
        dt=_get_attr_any(
            normalized,
            ("time_resolution_us",),
            _get_attr(
                timing, "time_resolution_us", _get_attr(gui, "time_resolution", np.nan)
            ),
        ),
        nx=_get_attr(normalized, "nx", _get_attr(gui, "nx", np.nan)),
        ny=_get_attr(normalized, "ny", _get_attr(gui, "ny", np.nan)),
        nz=_get_attr(normalized, "nz", _get_attr(gui, "nframe", np.nan)),
        nrep=_get_attr(normalized, "nrep", _get_attr(gui, "nrep", np.nan)),
        bitfile=_get_attr(gui, "bitFile", ""),
        time_bin_ns=_get_attr_any(
            normalized,
            ("time_bin_ns", "digital_time_bin_ns", "digital_timebin_ns"),
            _get_attr_any(
                timing,
                ("time_bin_ns", "digital_time_bin_ns", "digital_timebin_ns"),
                np.nan,
            ),
        ),
        pixel_dwell_time_us=_get_attr(
            normalized,
            "pixel_dwell_time_us",
            _get_attr(timing, "pixel_dwell_time_us", np.nan),
        ),
        pixel_dwell_time_ns=_get_attr(
            normalized,
            "pixel_dwell_time_ns",
            _get_attr(timing, "pixel_dwell_time_ns", np.nan),
        ),
        dfd_activate=dfd_activate,
        dfd_active=dfd_activate,
        dfd_trigger_selector=_get_attr(
            timing,
            "dfd_trigger_selector",
            _get_attr(fpga, "DFD_Trig_Selector", -1),
        ),
        dfd_laser_sync_debug=_get_attr(
            timing,
            "dfd_laser_sync_debug",
            _get_attr(fpga, "DFD_LaserSyncDebug", False),
        ),
    )

    dfd_freq = _get_attr(
        normalized,
        "laser_frequency_mhz",
        _get_attr(timing, "laser_frequency_mhz", None),
    )
    dfd_nbins = _get_attr_any(
        normalized,
        ("time_bins", "digital_time_bins", "digital_timebins"),
        _get_attr_any(
            timing, ("dfd_time_bins", "time_bins", "digital_time_bins"), None
        ),
    )
    if dfd_freq is not None:
        try:
            dfd_freq = float(dfd_freq)
            metadata._dfd_metadata_loaded = np.isfinite(dfd_freq)
        except (TypeError, ValueError):
            dfd_freq = None
    try:
        dfd_nbins = int(dfd_nbins)
    except (TypeError, ValueError):
        dfd_nbins = None
    metadata._dfd_freq = dfd_freq
    metadata._dfd_nbins = dfd_nbins
    return metadata


def _warn_dfd_metadata_fallback(filename: str, default_cycle_mhz: float) -> None:
    warnings.warn(
        (
            "\n"
            "================ WARNING ==============\n"
            "brighteyes.io failed to extract DFD metadata "
            f"from the bitfile name ({filename!r}).\n\n"
            "Falling back to defaults:\n"
            f"  - Laser cycle frequency: {default_cycle_mhz} MHz\n"
            "  - DFD bin count: NOT set\n\n"
            "If your data was acquired in DFD mode, THESE DEFAULTS ARE VERY "
            "LIKELY WRONG and will corrupt your analysis.\n\n"
            "You must explicitly set the correct DFD parameters in your "
            "analysis code.\n"
            "==========================================="
        ),
        stacklevel=2,
    )


def load_legacy_metadata(fname: str | PathLike[Any]) -> MCSMetadata:
    """Load metadata from a BrightEyes MCS HDF5 file.

    `print(load_legacy_metadata(fname))` prints one line per field.
    """
    with h5py.File(fname, "r") as h5_file:
        return _read_metadata(h5_file)


def print_legacy_metadata(fname: str | PathLike[Any]) -> None:
    """Print metadata from a BrightEyes MCS HDF5 file."""
    print(load_legacy_metadata(fname))


def load_legacy(
    fname: str | PathLike[Any], key: str = "data", data_format: str = "numpy"
) -> tuple[np.ndarray | h5py.Dataset, MCSMetadata]:
    """Load a dataset and metadata from a BrightEyes MCS HDF5 file.

    With `data_format="h5"` the dataset stays in the file, which remains open
    until the caller closes `dataset.file`.

    Raises
    ------
    ValueError
        If `data_format` is neither `"numpy"` nor `"h5"`.
    """
    if data_format == "numpy":
        with h5py.File(fname, "r") as h5_file:
            return _resolve_dataset(h5_file, key)[:], _read_metadata(h5_file)

    if data_format == "h5":
        h5_file = h5py.File(fname, "r")
        return _resolve_dataset(h5_file, key), _read_metadata(h5_file)

    raise ValueError("data_format must be 'numpy' or 'h5'")
