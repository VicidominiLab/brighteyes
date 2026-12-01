# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, src/brighteyes_mcs_dataprep/__init__.py at 821248e.
"""Data preparation utilities for BrightEyes MCS HDF5 files."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .alignment import Alignment
    from .channel_skew_estimator import estimate_channel_skew
    from .graph import (
        plot_calibration_fit_traces,
        plot_calibration_lifetime_summary,
        plot_calibration_shift_summary,
    )
    from .h5_data_calibrator import H5DataCalibrator, calibrate_h5_file

    IRF_from_data_deconvolution = Alignment.IRF_from_data_deconvolution
    clean_irf = Alignment.clean_irf
    clean_irf_stack = Alignment.clean_irf_stack
    fit_data_with_ref_or_irf = Alignment.fit_data_with_ref_or_irf
    fit_model_data = Alignment.fit_model_data
    generate_fit_maps = Alignment.generate_fit_maps
    perform_fit_data = Alignment.perform_fit_data

_ALIGNMENT_METHODS = {
    "IRF_from_data_deconvolution",
    "clean_irf",
    "clean_irf_stack",
    "fit_data_with_ref_or_irf",
    "fit_model_data",
    "generate_fit_maps",
    "perform_fit_data",
}

_LAZY_MODULES = {
    "H5DataCalibrator": "h5_data_calibrator",
    "calibrate_h5_file": "h5_data_calibrator",
    "estimate_channel_skew": "channel_skew_estimator",
    "plot_calibration_fit_traces": "graph",
    "plot_calibration_lifetime_summary": "graph",
    "plot_calibration_shift_summary": "graph",
}

__all__ = [
    "Alignment",
    "H5DataCalibrator",
    "IRF_from_data_deconvolution",
    "calibrate_h5_file",
    "clean_irf",
    "clean_irf_stack",
    "estimate_channel_skew",
    "fit_data_with_ref_or_irf",
    "fit_model_data",
    "generate_fit_maps",
    "perform_fit_data",
    "plot_calibration_fit_traces",
    "plot_calibration_lifetime_summary",
    "plot_calibration_shift_summary",
]


def __getattr__(name: str) -> Any:
    if name == "Alignment":
        module = import_module(".alignment", __name__)
        value = module.Alignment

    elif name in _ALIGNMENT_METHODS:
        module = import_module(".alignment", __name__)
        value = getattr(module.Alignment, name)

    elif name in _LAZY_MODULES:
        module = import_module(f".{_LAZY_MODULES[name]}", __name__)
        value = getattr(module, name)

    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
