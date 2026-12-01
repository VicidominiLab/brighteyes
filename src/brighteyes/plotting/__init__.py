"""Figures of every BrightEyes analysis, and the color maps they use.

The package needs matplotlib and matplotlib-scalebar, which the `plot` extra of
brighteyes installs.
"""

import importlib

for name in ("matplotlib", "matplotlib_scalebar"):
    try:
        importlib.import_module(name)
    except ModuleNotFoundError as error:
        raise ImportError(
            f"brighteyes.plotting needs {name}; install brighteyes[plot]"
        ) from error

from ._birfi import plot_birfi_fit, plot_birfi_forward_model, plot_channels
from ._calibration import (
    plot_calibration_fit_traces,
    plot_calibration_lifetime_summary,
    plot_calibration_shift_summary,
    plot_channel_skew_correction,
)
from ._colormaps import ColorMap2D, bluehot, greenhot, lifetime_colors
from ._frc import plot_frc
from ._images import (
    add_stack_sliders,
    plot_shift_vectors,
    show_dataset,
    show_depth_stack,
    show_fingerprint,
    show_flim,
    show_image,
    show_stack,
)
from ._lifetime import (
    apply_lifetime_equalizer,
    build_lifetime_equalizer,
    equalized_lifetime_ticks,
    plot_equalized_lifetime_summary,
    plot_lifetime_histogram,
    plot_lifetime_summary,
    show_flim_equalized,
)
from ._phasor import (
    plot_flim_image,
    plot_phasor,
    plot_single_phasor,
    plot_tau,
    plot_universal_circle,
)
from ._psf import plot_out_of_focus_curve
from ._selector import RegionSelector

__all__ = [
    "ColorMap2D",
    "RegionSelector",
    "add_stack_sliders",
    "apply_lifetime_equalizer",
    "bluehot",
    "build_lifetime_equalizer",
    "equalized_lifetime_ticks",
    "greenhot",
    "lifetime_colors",
    "plot_birfi_fit",
    "plot_birfi_forward_model",
    "plot_calibration_fit_traces",
    "plot_calibration_lifetime_summary",
    "plot_calibration_shift_summary",
    "plot_channel_skew_correction",
    "plot_channels",
    "plot_equalized_lifetime_summary",
    "plot_flim_image",
    "plot_frc",
    "plot_lifetime_histogram",
    "plot_lifetime_summary",
    "plot_out_of_focus_curve",
    "plot_phasor",
    "plot_shift_vectors",
    "plot_single_phasor",
    "plot_tau",
    "plot_universal_circle",
    "show_dataset",
    "show_depth_stack",
    "show_fingerprint",
    "show_flim",
    "show_flim_equalized",
    "show_image",
    "show_stack",
]
