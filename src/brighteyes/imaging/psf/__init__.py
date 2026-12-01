"""Point spread function simulation and estimation."""

from ._detector import (
    GridParametersLike,
    PinholeShape,
    convert_channel_layout,
    detector_coordinates,
    detector_mask,
    pinhole_mask,
)
from ._estimation import (
    GridFinder,
    choose_upsampling,
    combine_psf_irf,
    compare_psf_planes,
    estimate_psf_from_data,
    estimate_psf_width,
    find_max_discrepancy_plane,
    find_out_of_focus_plane,
)
from ._magnification import (
    estimate_magnification,
    magnification_loss,
    rectangle_function,
    simulate_scalar_detection_psf,
    simulate_scalar_psf,
    theoretical_shift,
)
from ._misalignment import center_psf, estimate_misalignment
from ._psf import (
    GridParameters,
    SimulationSettings,
    simulate_psf,
    simulate_spad_psf,
)
from ._shift_vectors import (
    detector_shift_vectors,
    estimate_detector_geometry,
    fit_shift_vectors,
    mirror_matrix,
    rotation_matrix,
    select_central_shifts,
    shift_vector_loss,
    shift_vectors_from_parameters,
    transform_shift_vectors,
)

__all__ = [
    "GridFinder",
    "GridParameters",
    "GridParametersLike",
    "PinholeShape",
    "SimulationSettings",
    "center_psf",
    "choose_upsampling",
    "combine_psf_irf",
    "compare_psf_planes",
    "convert_channel_layout",
    "detector_coordinates",
    "detector_mask",
    "detector_shift_vectors",
    "estimate_detector_geometry",
    "estimate_magnification",
    "estimate_misalignment",
    "estimate_psf_from_data",
    "estimate_psf_width",
    "find_max_discrepancy_plane",
    "find_out_of_focus_plane",
    "fit_shift_vectors",
    "magnification_loss",
    "mirror_matrix",
    "pinhole_mask",
    "rectangle_function",
    "rotation_matrix",
    "select_central_shifts",
    "shift_vector_loss",
    "shift_vectors_from_parameters",
    "simulate_psf",
    "simulate_scalar_detection_psf",
    "simulate_scalar_psf",
    "simulate_spad_psf",
    "theoretical_shift",
    "transform_shift_vectors",
]
