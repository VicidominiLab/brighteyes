# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/__init__.py at 85f0d96.
"""Public package API for BrightEyes FLISM utilities."""

from brighteyes.mcs.dataprep import Alignment, H5DataCalibrator, calibrate_h5_file

from .flism_data import FlimData
from .graph_tools import (
    plot_calibration_fit_traces,
    plot_calibration_lifetime_summary,
    plot_calibration_shift_summary,
    plot_channel_skew_correction,
    plot_equalized_lifetime_summary,
    plot_lifetime_histogram,
    plot_lifetime_summary,
)
from .tools_phasor import (
    apply_lifetime_equalizer,
    build_lifetime_equalizer,
    equalized_lifetime_tick_values,
    plot_phasor,
    plot_tau,
    plot_universal_circle,
    show_flim_equalized,
)

IRF_from_data_deconvolution = Alignment.IRF_from_data_deconvolution
fit_data_with_ref_or_irf = Alignment.fit_data_with_ref_or_irf
fit_model_data = Alignment.fit_model_data
perform_fit_data = Alignment.perform_fit_data
clean_irf = Alignment.clean_irf
clean_irf_stack = Alignment.clean_irf_stack
generate_fit_maps = Alignment.generate_fit_maps

__all__ = [
    "Alignment",
    "FlimData",
    "H5DataCalibrator",
    "IRF_from_data_deconvolution",
    "apply_lifetime_equalizer",
    "build_lifetime_equalizer",
    "calibrate_h5_file",
    "clean_irf",
    "clean_irf_stack",
    "equalized_lifetime_tick_values",
    "fit_data_with_ref_or_irf",
    "fit_model_data",
    "generate_fit_maps",
    "perform_fit_data",
    "plot_calibration_fit_traces",
    "plot_calibration_lifetime_summary",
    "plot_calibration_shift_summary",
    "plot_channel_skew_correction",
    "plot_equalized_lifetime_summary",
    "plot_lifetime_histogram",
    "plot_lifetime_summary",
    "plot_phasor",
    "plot_tau",
    "plot_universal_circle",
    "show_flim_equalized",
]
