# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/flism_data.py at 85f0d96.
"""The global histograms of a FLIM sample and of its reference, and their phasors."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import h5py
import numpy as np
from numpy.typing import NDArray

from ...common import correct_phasor, phasor
from ...io import load_legacy_metadata

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...io import MCSMetadata

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]

SPAD_DATA_KEYS = ("raw/spad", "data")
AUX_DATA_KEYS = ("raw/aux", "data_channels_extra")


@dataclass(frozen=True, eq=False, kw_only=True)
class FlimData:
    """The global histograms of a FLIM sample and of its reference.

    [`load_flim_data`][brighteyes.imaging.flism.load_flim_data] reads them
    from MCS files.

    Attributes
    ----------
    data_hist, data_hist_irf
        The (time, channel) histogram of the sample and of the reference,
        summed over every other axis.
    data_laser_hist, data_laser_hist_irf
        The histogram of the laser channel of the sample and of the reference.
    metadata, metadata_irf
        The metadata of the sample file and of the reference file.
    freq_exc
        The excitation frequency, in hertz.
    correction_coeff
        A phasor correction coefficient, or None.
    """

    data_hist: FloatArray
    data_hist_irf: FloatArray
    data_laser_hist: FloatArray
    data_laser_hist_irf: FloatArray
    metadata: MCSMetadata | None = None
    metadata_irf: MCSMetadata | None = None
    freq_exc: float = 41.48e6
    correction_coeff: complex | None = None
    step_size: int | None = None
    sub_image_dim: int = 100


def load_flim_data(
    data_path: str,
    reference_path: str | None = None,
    freq_exc: float = 41.48e6,
    correction_coeff: complex | Sequence[float] | np.ndarray[Any, Any] | None = None,
    step_size: int | None = None,
    sub_image_dim: int = 100,
    pre_filter: str | float | None = None,
) -> FlimData:
    """Read the global histograms of a FLIM sample, and of its reference if given.

    Without a reference, its histograms are zeros. `pre_filter` changes both
    histograms the same way: `"normalize"` scales each channel to the range
    [0, 1], and a number sets every bin below that fraction of its channel's
    maximum to the inverse of the largest such bin. A list or an array of two
    values as `correction_coeff` gives its real and its imaginary part.

    Warns
    -----
    RuntimeWarning
        If `pre_filter` is neither a string nor a number.
    """
    data_hist, data_laser_hist = _read_histograms(data_path, "SPAD data")
    metadata = load_legacy_metadata(data_path)
    if reference_path is not None:
        data_hist_irf, data_laser_hist_irf = _read_histograms(
            reference_path, "SPAD IRF data"
        )
        metadata_irf = load_legacy_metadata(reference_path)
    else:
        data_hist_irf = np.zeros(data_hist.shape)
        data_laser_hist_irf = np.zeros(data_hist.shape[0])
        metadata_irf = None

    match pre_filter:
        case None:
            pass
        case str() | int() | float():
            data_hist = _pre_filter(data_hist, pre_filter)
            data_hist_irf = _pre_filter(data_hist_irf, pre_filter)
        case _:
            # reachable for callers that pass a type the annotation excludes
            warnings.warn(  # type: ignore[unreachable]
                f"Ignoring unsupported pre_filter value {pre_filter!r}",
                RuntimeWarning,
                stacklevel=2,
            )

    coefficient: complex | None = None
    if isinstance(correction_coeff, (list, np.ndarray)):
        coefficient = correction_coeff[0] + 1j * correction_coeff[1]
    if isinstance(correction_coeff, complex):
        coefficient = correction_coeff

    return FlimData(
        data_hist=data_hist,
        data_hist_irf=data_hist_irf,
        data_laser_hist=data_laser_hist,
        data_laser_hist_irf=data_laser_hist_irf,
        metadata=metadata,
        metadata_irf=metadata_irf,
        freq_exc=freq_exc,
        correction_coeff=coefficient,
        step_size=step_size,
        sub_image_dim=sub_image_dim,
    )


def _pre_filter(histogram: FloatArray, pre_filter: str | float) -> FloatArray:
    """Return the histogram normalised as `load_flim_data` describes."""
    if isinstance(pre_filter, str):
        if pre_filter != "normalize":
            return histogram
        return cast(
            "FloatArray",
            (histogram - np.nanmin(histogram.T, axis=1))
            / (np.nanmax(histogram.T, axis=1) - np.nanmin(histogram.T, axis=1)),
        )
    scaled = histogram / np.max(histogram, axis=0)
    scaled[scaled < pre_filter] = 1.0 / np.max(histogram[scaled < pre_filter], axis=0)
    return cast("FloatArray", scaled)


def _first_dataset(
    handle: h5py.File | h5py.Group, candidates: Sequence[str], label: str
) -> h5py.Dataset:
    """Find the first matching HDF5 dataset."""
    for key in candidates:
        if key in handle and isinstance(handle[key], h5py.Dataset):
            return handle[key]
    tried = ", ".join(candidates)
    raise KeyError(f"could not find {label} dataset; tried {tried}")


def _sum_to_time_channel(dataset: h5py.Dataset) -> FloatArray:
    """Sum all axes except time and channel."""
    if dataset.ndim < 2:
        raise ValueError(
            f"dataset must have time and channel as final axes, got {dataset.shape}"
        )
    axes = tuple(range(dataset.ndim - 2))
    return cast("FloatArray", np.asarray(dataset[...], dtype=np.float64).sum(axis=axes))


def _load_aux_laser_histogram(
    handle: h5py.File | h5py.Group, bin_number: int
) -> FloatArray:
    """Load and sum the auxiliary laser histogram."""
    try:
        aux_data = _first_dataset(handle, AUX_DATA_KEYS, "aux data")
    except KeyError:
        return np.zeros(bin_number, dtype=np.float64)
    if aux_data.shape[-1] <= 1:
        return np.zeros(int(aux_data.shape[-2]), dtype=np.float64)
    aux_hist = _sum_to_time_channel(aux_data)
    return aux_hist[:, 1]


def _read_histograms(path: str, label: str) -> tuple[FloatArray, FloatArray]:
    """Return the summed SPAD histogram and the laser histogram of an MCS file."""
    with h5py.File(path, "r") as handle:
        histogram = _sum_to_time_channel(_first_dataset(handle, SPAD_DATA_KEYS, label))
        return histogram, _load_aux_laser_histogram(handle, histogram.shape[0])


def global_phasor(flim: FlimData, reference: bool = False) -> ComplexArray:
    """Return the phasor of each channel of the sample, or of the reference."""
    histogram = flim.data_hist_irf if reference else flim.data_hist
    return phasor(histogram, threshold=1, time_axis=0)


def laser_phasor(flim: FlimData, reference: bool = False) -> ComplexArray:
    """Return the phasor of the laser histogram, as a 0-d array."""
    histogram = flim.data_laser_hist_irf if reference else flim.data_laser_hist
    return phasor(histogram, threshold=1)


def correction_coefficient(
    flim: FlimData, dfd_freq: float = 41.48e6, tau: float = 10e-9
) -> ComplexArray:
    """Return the coefficient that corrects each channel's phasor to a lifetime of `tau`.

    `dfd_freq` is the frequency of the laser, in hertz, and `tau` the known
    lifetime of the sample, in seconds.
    """
    dfd_time = 1.0 / dfd_freq

    phasors_global = global_phasor(flim)
    ppp = phasors_global / abs(phasors_global)

    theta = 2 * np.pi * tau / dfd_time
    DeltaM = np.abs(phasors_global) / np.abs(np.cos(theta))

    DeltaPhi = np.exp(1j * theta)
    return cast("ComplexArray", 1.0 / (ppp * DeltaM * DeltaPhi))


def corrected_global_phasor(
    flim: FlimData,
    coeff: complex = 1.0,
    laser_correction: bool = True,
    reference: bool = False,
) -> ComplexArray:
    """Return the phasors of `global_phasor`, scaled by `coeff`.

    With `laser_correction`, the phasors are also turned back by the phase of
    the sample's laser phasor, for the reference too.
    """
    # TODO: the reference is corrected with the sample's laser phasor, not its own
    # (laser_phasor(flim, reference=True)); needs discussion with the FLISM authors.
    return cast(
        "ComplexArray",
        correct_phasor(
            global_phasor(flim, reference),
            cast("complex", laser_phasor(flim)),
            coeff,
            laser_correction,
        ),
    )
