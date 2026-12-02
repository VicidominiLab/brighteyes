"""Record moved definitions and intentional removals."""

from collections.abc import Callable, Mapping
from functools import wraps
from importlib import import_module
from typing import Any

from brighteyes.common import select_device
from brighteyes.io import load_legacy_metadata

_reader = "brighteyes_mcs_reader.reader"
_legacy = "brighteyes_mcs_reader.reader_legacy"
_writers = "brighteyes_mcs_dataprep.h5_output_writers"
_hash = "brighteyes_mcs_dataprep.h5_file_hash"
_calibrator = "brighteyes_mcs_dataprep.h5_data_calibrator"
_graph = "brighteyes_mcs_dataprep.graph"
_detector = "brighteyes_ism.simulation.detector"
_psf_sim = "brighteyes_ism.simulation.PSF_sim"
_tubulin = "brighteyes_ism.simulation.Tubulin_sim"
_shifts = "s2ism.shift_vectors_minimizer"
_estimator = "s2ism.psf_estimator"
_grid = f"{_psf_sim}:GridParameters"
_settings = f"{_psf_sim}:simSettings"
_tubulin_settings = f"{_tubulin}:tubSettings"

_module_moves = {
    ("brighteyes_ism.analysis.FRC_lib", "brighteyes.imaging.frc"): ("fixed_threshold",),
    ("brighteyes_ism.analysis.Tools_lib", "brighteyes.imaging"): ("fingerprint",),
    ("brighteyes_ism.analysis.Tools_lib", "brighteyes.imaging.s2ism"): (
        "kl_divergence",
    ),
    ("brighteyes_ism.analysis.Graph_lib", "brighteyes.plotting"): (
        "ColorMap2D",
        "show_flim",
    ),
    ("brighteyes_ism.simulation.PSF_sim", "brighteyes.imaging.psf"): (
        "GridParameters",
    ),
    ("s2ism.shift_vectors_minimizer", "brighteyes.imaging.psf"): (
        "mirror_matrix",
        "rotation_matrix",
        "transform_shift_vectors",
    ),
    ("s2ism.psf_estimator", "brighteyes.imaging.psf"): ("combine_psf_irf",),
    ("brighteyes_ism.analysis.FocusISM_lib", "brighteyes.imaging.focus_ism"): (
        "fingerprint_model",
    ),
    ("brighteyes_ism.simulation.utils", "brighteyes.common"): ("partial_convolution",),
    ("s2ism.s2ism", "brighteyes.common"): ("partial_convolution_rfft",),
    ("birfi.utils", "brighteyes.common"): ("partial_convolution",),
    ("s2ism.dataio", "brighteyes.io"): ("is_mcs_file",),
    (_reader, "brighteyes.io"): (
        "DatasetInfo",
        "Signal",
        "list_datasets",
        "load_raw",
        "load_virtual_channel",
        "read_signal",
    ),
    (_legacy, "brighteyes.io"): ("MCSMetadata",),
    (_writers, "brighteyes.io"): ("ensure_output_group",),
    (_hash, "brighteyes.io"): ("channel_fingerprint",),
    ("brighteyes_flism.graph_tools", "brighteyes.io"): (
        "load_calibration_fit_traces",
        "load_calibration_summary",
    ),
    (
        "brighteyes_mcs_dataprep.channel_skew_estimator",
        "brighteyes.calibration",
    ): ("estimate_channel_skew",),
    (_graph, "brighteyes.plotting"): (
        "plot_calibration_fit_traces",
        "plot_calibration_lifetime_summary",
        "plot_calibration_shift_summary",
        "plot_lifetime_histogram",
    ),
    ("brighteyes_flism.graph_tools", "brighteyes.plotting"): (
        "plot_calibration_fit_traces",
        "plot_calibration_lifetime_summary",
        "plot_calibration_shift_summary",
        "plot_channel_skew_correction",
        "plot_equalized_lifetime_summary",
        "plot_lifetime_histogram",
        "plot_lifetime_summary",
    ),
    ("brighteyes_flism.tools_phasor", "brighteyes.imaging.flism"): (
        "align_image",
        "calibrate_phasor",
        "estimate_irf",
        "find_temporal_shifts",
    ),
    ("brighteyes_flism.flism_data", "brighteyes.imaging.flism"): ("FlimData",),
    ("brighteyes_flism.tools_phasor", "brighteyes.plotting"): (
        "apply_lifetime_equalizer",
        "build_lifetime_equalizer",
        "plot_flim_image",
        "plot_phasor",
        "plot_tau",
        "plot_universal_circle",
        "show_flim_equalized",
    ),
}

# old module-level names that moved under another name
_renames = {
    "birfi.utils:estimate_lifetime": "brighteyes.common:estimate_lifetime_from_centroid",
    "birfi.utils:generate_truncated_exponential": "brighteyes.common:truncated_exponential",
    "brighteyes_flism.graph_tools:threshold_lifetime_map": "brighteyes.common:threshold_lifetime_map",
    "brighteyes_flism.graph_tools:weighted_lifetime_stats": "brighteyes.common:weighted_lifetime_statistics",
    "brighteyes_flism.tools_phasor:calculate_m_phi_tau_phi_tau_m": "brighteyes.common:phasor_lifetimes",
    "brighteyes_flism.tools_phasor:calculate_phasor_on_img": "brighteyes.common:phasor_map",
    "brighteyes_flism.tools_phasor:calculate_tau_m": "brighteyes.common:tau_m",
    "brighteyes_flism.tools_phasor:calculate_tau_phi": "brighteyes.common:tau_phi",
    "brighteyes_flism.tools_phasor:correct_phasor": "brighteyes.common:correct_phasor",
    "brighteyes_flism.tools_phasor:correction_phasor": "brighteyes.common:phasor_correction",
    "brighteyes_flism.tools_phasor:estimate_lifetime_from_birfi": "brighteyes.common:estimate_lifetime_from_decay_window",
    "brighteyes_flism.tools_phasor:estimate_lifetime_from_circmean": "brighteyes.common:estimate_lifetime_from_circular_mean",
    "brighteyes_flism.tools_phasor:estimate_lifetime_from_log": "brighteyes.common:estimate_lifetime_from_log_fit",
    "brighteyes_flism.tools_phasor:g0s0_to_m_phi": "brighteyes.common:phasor_to_polar",
    "brighteyes_flism.tools_phasor:m_phi_to_complex": "brighteyes.common:polar_to_complex",
    "brighteyes_flism.tools_phasor:m_phi_to_g0s0": "brighteyes.common:polar_to_phasor",
    "brighteyes_flism.tools_phasor:median_phasors": "brighteyes.common:median_filter_phasors",
    "brighteyes_flism.tools_phasor:periodic_single_exponential_model": "brighteyes.common:centered_periodic_exponential",
    "brighteyes_flism.tools_phasor:phasor": "brighteyes.common:phasor",
    "brighteyes_flism.tools_phasor:threshold_intensity": "brighteyes.common:threshold_intensity",
    "brighteyes_flism.tools_phasor:threshold_phasor": "brighteyes.common:threshold_phasor",
    "brighteyes_ism.analysis.FocusISM_lib:gaussian": "brighteyes.common:normalized_gaussian_2d",
    "brighteyes_ism.analysis.Tools_lib:GaussMultVar": "brighteyes.common:multivariate_gaussian",
    f"{_graph}:weighted_lifetime_stats": "brighteyes.common:weighted_lifetime_statistics",
    "brighteyes_mcs_dataprep.tools_phasor:estimate_lifetime_from_birfi": "brighteyes.common:estimate_lifetime_from_decay_window",
    "brighteyes_mcs_dataprep.tools_phasor:estimate_lifetime_from_circmean": "brighteyes.common:estimate_lifetime_from_circular_mean",
    "brighteyes_mcs_dataprep.tools_phasor:estimate_lifetime_from_log": "brighteyes.common:estimate_lifetime_from_log_fit",
    "s2ism.misalignment:gaussian_2d": "brighteyes.common:gaussian_2d",
    "s2ism.misalignment:gaussian_fit": "brighteyes.common:fit_gaussian_2d",
    "s2ism.misalignment:residuals": "brighteyes.common._fitting:_gaussian_2d_residuals",
    "brighteyes_ism.analysis.APR_lib:hann2d": "brighteyes.common:hann_window_2d",
    "brighteyes_ism.analysis.APR_lib:APR": "brighteyes.imaging.apr:apr",
    "brighteyes_ism.analysis.APR_lib:ShiftVectors": (
        "brighteyes.imaging.apr:estimate_shift_vectors"
    ),
    "brighteyes_ism.analysis.APR_lib:Reassignment": (
        "brighteyes.imaging.apr:reassign_channels"
    ),
    "brighteyes_ism.analysis.Deconv_lib:MultiImg_RL_FFT": (
        "brighteyes.imaging.deconvolution:richardson_lucy_multi_image"
    ),
    "brighteyes_ism.analysis.FRC_lib:FRC": "brighteyes.imaging.frc:curve",
    "brighteyes_ism.analysis.FRC_lib:FRC_resolution": (
        "brighteyes.imaging.frc:resolution"
    ),
    "brighteyes_ism.analysis.FRC_lib:nsigma_threshold": (
        "brighteyes.imaging.frc:sigma_threshold"
    ),
    "brighteyes_ism.analysis.FRC_lib:timeFRC": "brighteyes.imaging.frc:over_time",
    "brighteyes_ism.analysis.FocusISM_lib:FitFingerprint": (
        "brighteyes.imaging.focus_ism:fit_fingerprint"
    ),
    "brighteyes_ism.analysis.FocusISM_lib:focusISM": (
        "brighteyes.imaging.focus_ism:focus_ism"
    ),
    "brighteyes_ism.analysis.FocusISM_lib:gaussian_model": (
        "brighteyes.imaging.focus_ism:two_gaussian_model"
    ),
    "brighteyes_ism.analysis.FocusISM_lib:pixel_fit_1": (
        "brighteyes.imaging.focus_ism:fit_pixel"
    ),
    "brighteyes_ism.analysis.FocusISM_lib:pixel_fit_2": (
        "brighteyes.imaging.focus_ism:fit_pixel"
    ),
    f"{_detector}:circle": "brighteyes.imaging.psf:pinhole_mask",
    f"{_detector}:square": "brighteyes.imaging.psf:pinhole_mask",
    f"{_detector}:hexagon": "brighteyes.imaging.psf:pinhole_mask",
    f"{_detector}:det_coords": "brighteyes.imaging.psf:detector_coordinates",
    f"{_detector}:custom_detector": "brighteyes.imaging.psf:detector_mask",
    f"{_detector}:hex_to_airy": "brighteyes.imaging.psf:convert_channel_layout",
    f"{_detector}:airy_to_hex": "brighteyes.imaging.psf:convert_channel_layout",
    f"{_psf_sim}:simSettings": "brighteyes.imaging.psf:SimulationSettings",
    f"{_psf_sim}:singlePSF": "brighteyes.imaging.psf:simulate_psf",
    f"{_psf_sim}:SPAD_PSF_3D": "brighteyes.imaging.psf:simulate_spad_psf",
    f"{_psf_sim}:SPAD_PSF_2D": "brighteyes.imaging.psf:simulate_spad_psf",
    "s2ism.mag_finder:scalar_psf": "brighteyes.imaging.psf:simulate_scalar_psf",
    "s2ism.mag_finder:scalar_psf_det": (
        "brighteyes.imaging.psf:simulate_scalar_detection_psf"
    ),
    "s2ism.mag_finder:rect": "brighteyes.imaging.psf:rectangle_function",
    "s2ism.mag_finder:shift_value": "brighteyes.imaging.psf:theoretical_shift",
    "s2ism.mag_finder:loss_shift": "brighteyes.imaging.psf:magnification_loss",
    "s2ism.mag_finder:loss_minimizer": "brighteyes.imaging.psf:estimate_magnification",
    "s2ism.mag_finder:find_mag": "brighteyes.imaging.psf:estimate_magnification",
    "s2ism.misalignment:find_misalignment": (
        "brighteyes.imaging.psf:estimate_misalignment"
    ),
    "s2ism.misalignment:realign_psf": "brighteyes.imaging.psf:center_psf",
    f"{_shifts}:shift_matrix": "brighteyes.imaging.psf:detector_shift_vectors",
    f"{_shifts}:crop_shift": "brighteyes.imaging.psf:select_central_shifts",
    f"{_shifts}:loss_shifts": "brighteyes.imaging.psf:shift_vector_loss",
    f"{_shifts}:loss_minimizer": "brighteyes.imaging.psf:fit_shift_vectors",
    f"{_shifts}:find_parameters": "brighteyes.imaging.psf:estimate_detector_geometry",
    f"{_shifts}:calc_shift_vectors": (
        "brighteyes.imaging.psf:shift_vectors_from_parameters"
    ),
    f"{_estimator}:psf_width": "brighteyes.imaging.psf:estimate_psf_width",
    f"{_estimator}:psf_estimator_from_data": (
        "brighteyes.imaging.psf:estimate_psf_from_data"
    ),
    f"{_estimator}:find_upsampling": "brighteyes.imaging.psf:choose_upsampling",
    f"{_estimator}:find_out_of_focus": "brighteyes.imaging.psf:find_out_of_focus_plane",
    f"{_estimator}:find_out_of_focus_from_param": (
        "brighteyes.imaging.psf:find_out_of_focus_plane"
    ),
    f"{_estimator}:find_max_discrepancy": (
        "brighteyes.imaging.psf:find_max_discrepancy_plane"
    ),
    f"{_estimator}:conditioning": "brighteyes.imaging.psf:compare_psf_planes",
    f"{_tubulin}:tubSettings": "brighteyes.imaging.simulator:TubulinSettings",
    "brighteyes_ism.simulation.simulator:ImageSimulator": (
        "brighteyes.imaging.simulator:simulate_image"
    ),
    f"{_estimator}:GridFinder": "brighteyes.imaging.psf:estimate_grid",
    "birfi.birfi:Birfi": "brighteyes.imaging.birfi:birfi",
    f"{_tubulin}:thetaVariation": "brighteyes.imaging.simulator:theta_variation",
    f"{_tubulin}:getElipsoid": "brighteyes.imaging.simulator:ellipsoid",
    f"{_tubulin}:functionPhTub": "brighteyes.imaging.simulator:tubulin_phantom",
    "s2ism.s2ism:batch_reconstruction": (
        "brighteyes.imaging.s2ism:reconstruct_in_batches"
    ),
    "s2ism.s2ism:data_driven_reconstruction": (
        "brighteyes.imaging.s2ism:reconstruct_data_driven"
    ),
    "s2ism.s2ism:max_likelihood_reconstruction": (
        "brighteyes.imaging.s2ism:reconstruct_max_likelihood"
    ),
    "brighteyes_ism.analysis.FRC_lib:hann2d": "brighteyes.common:hann_window_2d",
    "brighteyes_ism.analysis.FRC_lib:radial_profile": "brighteyes.common:radial_profile",
    "brighteyes_ism.analysis.FRC_lib:smooth": "brighteyes.common:smooth",
    "brighteyes_ism.analysis.Tools_lib:sigmoid": "brighteyes.common:radial_sigmoid",
    "birfi.utils:median_filter": "brighteyes.common:median_filter",
    "birfi.utils:pad_tensor": "brighteyes.common:pad_tensor",
    "brighteyes_flism.graph_tools:crop_2d": "brighteyes.common:crop_border",
    "brighteyes_flism.graph_tools:normalize_histogram": (
        "brighteyes.common:normalize_histogram"
    ),
    "brighteyes_flism.tools_phasor:fourier_shift": "brighteyes.common:shift_fourier",
    "brighteyes_flism.tools_phasor:flatten_and_remove_nan": (
        "brighteyes.common:flatten_finite"
    ),
    "brighteyes_flism.tools_phasor:pad_tensor": "brighteyes.common:pad_tensor",
    "brighteyes_flism.tools_phasor:partial_convolution_fft": (
        "brighteyes.common:partial_convolution"
    ),
    "brighteyes_flism.tools_phasor:torch_median_filter": (
        "brighteyes.common:median_filter"
    ),
    "brighteyes_ism.analysis.Deconv_lib:PadDataset": "brighteyes.common:pad_spatial",
    "brighteyes_ism.analysis.Deconv_lib:UnpadDataset": (
        "brighteyes.common:unpad_spatial"
    ),
    "brighteyes_ism.analysis.Tools_lib:CropEdge": "brighteyes.common:crop_edges",
    "brighteyes_ism.analysis.Tools_lib:DownSample": "brighteyes.common:downsample",
    "brighteyes_ism.analysis.Tools_lib:Reorder": "brighteyes.common:reorder_axes",
    "brighteyes_ism.analysis.Tools_lib:UpSample": "brighteyes.common:upsample",
    f"{_graph}:normalize_histogram": "brighteyes.common:normalize_histogram",
    "s2ism.dataio:list_mcs_datasets": "brighteyes.io:list_datasets",
    "s2ism.dataio:load_mcs": "brighteyes.io:load_legacy",
    "s2ism.dataio:read_mcs_signal": "brighteyes.io:read_signal",
    f"{_reader}:is_brightemcs_h5": "brighteyes.io:is_mcs_file",
    f"{_reader}:is_brighteyes_mcs_h5": "brighteyes.io:is_mcs_file",
    f"{_reader}:load_default_output_spad": "brighteyes.io:load_default_output",
    f"{_legacy}:load": "brighteyes.io:load_legacy",
    f"{_legacy}:metadata": "brighteyes.io:MCSMetadata",
    f"{_legacy}:metadata_load": "brighteyes.io:load_legacy_metadata",
    f"{_legacy}:metadata_print": "brighteyes.io:load_legacy_metadata",
    f"{_reader}:load_default_irf": "brighteyes.io:load_default_trace",
    f"{_reader}:load_default_ref": "brighteyes.io:load_default_trace",
    f"{_writers}:H5OutputProduct": "brighteyes.io:OutputProduct",
    f"{_writers}:resolve_output_run_id": "brighteyes.io:resolve_run_id",
    f"{_writers}:write_attrs": "brighteyes.io:write_attributes",
    f"{_writers}:write_h5_output_run": "brighteyes.io:write_output_run",
    f"{_hash}:channel_fingerprint_file_hash": "brighteyes.io:fingerprint_hash",
    f"{_hash}:channel_fingerprint_file_hash_attrs": (
        "brighteyes.io:fingerprint_hash_attributes"
    ),
    f"{_calibrator}:H5OutputBuilder": "brighteyes.io:OutputBuilder",
    f"{_calibrator}:add_output_to_h5_file": "brighteyes.io:build_output",
    f"{_calibrator}:build_h5_output": "brighteyes.io:build_output",
    f"{_calibrator}:show_h5_structure": "brighteyes.io:show_structure",
    f"{_calibrator}:show_h5_structure_html": "brighteyes.io:show_structure_html",
    f"{_calibrator}:H5DataCalibrator": "brighteyes.calibration:Calibrator",
    f"{_calibrator}:calibrate_h5_file": "brighteyes.calibration:calibrate_file",
    "brighteyes_flism._fit_maps:generate_fit_maps": (
        "brighteyes.calibration:fit_lifetime_maps"
    ),
    "brighteyes_ism.analysis.Graph_lib:ShowImg": "brighteyes.plotting:show_image",
    "brighteyes_ism.analysis.Graph_lib:ShowStack": "brighteyes.plotting:show_stack",
    "brighteyes_ism.analysis.Graph_lib:StackSlider": (
        "brighteyes.plotting:add_stack_sliders"
    ),
    "brighteyes_ism.analysis.Graph_lib:ShowDataset": (
        "brighteyes.plotting:show_dataset"
    ),
    "brighteyes_ism.analysis.Graph_lib:PlotShiftVectors": (
        "brighteyes.plotting:plot_shift_vectors"
    ),
    "brighteyes_ism.analysis.Graph_lib:ShowFingerprint": (
        "brighteyes.plotting:show_fingerprint"
    ),
    "brighteyes_ism.analysis.Graph_lib:depth_stack": (
        "brighteyes.plotting:show_depth_stack"
    ),
    "brighteyes_ism.analysis.FRC_lib:plotFRC": "brighteyes.plotting:plot_frc",
    "brighteyes_ism.analysis.FocusISM_lib:Selector": (
        "brighteyes.plotting:RegionSelector"
    ),
    "birfi.utils:plot_dataset": "brighteyes.plotting:plot_channels",
    "brighteyes_flism.tools_phasor:cmap2d": "brighteyes.plotting:lifetime_colors",
    "brighteyes_flism.tools_phasor:equalized_lifetime_tick_values": (
        "brighteyes.plotting:equalized_lifetime_ticks"
    ),
    "brighteyes_flism.tools_phasor:plot_funny_single_phasor": (
        "brighteyes.plotting:plot_single_phasor"
    ),
    "brighteyes_flism.tools_phasor:find_shifts_irf_data": (
        "brighteyes.imaging.flism:find_irf_shifts"
    ),
    "brighteyes_flism.tools_phasor:calculate_phasor_on_img_ch": (
        "brighteyes.imaging.flism:write_channel_phasors"
    ),
    "brighteyes_flism.tools_phasor:align_decays": (
        "brighteyes.imaging.flism:align_image"
    ),
    "brighteyes_flism.tools_phasor:phasor_h5": (
        "brighteyes.imaging.flism:write_pixel_phasors"
    ),
    "brighteyes_flism.tools_phasor:richardson_lucy_deconvolution": (
        "brighteyes.imaging.flism:estimate_irf"
    ),
    "brighteyes_flism.tools_phasor:calculate_phasor_on_img_pixels": (
        "brighteyes.imaging.flism:write_pixel_phasors"
    ),
    "brighteyes_flism.tools_phasor:show_lifetime_histogram": (
        "brighteyes.plotting:plot_lifetime_histogram"
    ),
}

paths = {
    f"{old}:{name}": f"{new}:{name}"
    for (old, new), names in _module_moves.items()
    for name in names
} | _renames
removed: dict[str, str] = {
    "brighteyes_ism.analysis.Deconv_lib:FRC_MultiImg_RL_FFT": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:FRC_MultiImg_RL_FFT_2": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:MultiImg_RL_FFT_2": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:PSF_FRC": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:convolution_matrix": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:deconv_RL_FFT": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:deconv_Wiener": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:deconv_Wiener_FFT": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:disk2d": "removed from imaging",
    "brighteyes_ism.analysis.Deconv_lib:gauss2d": "removed from imaging",
    "brighteyes_ism.analysis.Tools_lib:ArgMaxND": "removed from imaging",
    "brighteyes_ism.analysis.Tools_lib:FWHM": "removed from imaging",
    "brighteyes_ism.analysis.Tools_lib:RadialSpectrum": "removed from imaging",
    "brighteyes_ism.analysis.Tools_lib:check_saturation": "removed from imaging",
    "brighteyes_ism.analysis.Tools_lib:fit_to_gaussian": "removed from imaging",
    "brighteyes_ism.analysis.Tools_lib:low_pass": "removed from imaging",
    "brighteyes_ism.analysis.Tools_lib:normalized_absolute_difference": "removed from imaging",
    "brighteyes_ism.analysis.Tools_lib:point_cloud_from_img": "removed from imaging",
}

_alignment = "brighteyes_mcs_dataprep.alignment:Alignment"
members: dict[str, str] = {
    f"{_alignment}.curve_fit_circular": "brighteyes.common:curve_fit_circular",
    f"{_alignment}.fit_maps_to_stack": "brighteyes.common:lifetime_maps_to_stack",
    f"{_alignment}.model_data": "brighteyes.common:periodic_exponential_decay",
    f"{_alignment}.rectangular_IRF": "brighteyes.common:rectangular_irf",
    f"{_alignment}.centroid": "brighteyes.common:centroid",
    f"{_alignment}.hist_for_plot": "brighteyes.common:as_numpy",
    f"{_alignment}.linear_shift": "brighteyes.common:shift_linear",
    f"{_alignment}.median_filter": "brighteyes.common:median_filter",
    f"{_alignment}.pad_tensor": "brighteyes.common:pad_tensor",
    f"{_alignment}.partial_convolution_fft": "brighteyes.common:partial_convolution",
    f"{_alignment}.to_numpy_1d": "brighteyes.common:as_numpy",
    f"{_alignment}.to_torch_1d": "brighteyes.common:as_tensor",
    f"{_alignment}.sum_channel_applying_shifts": (
        "brighteyes.common:sum_shifted_channels"
    ),
    f"{_alignment}.clean_irf": "brighteyes.calibration:clean_irf",
    f"{_alignment}.clean_irf_stack": "brighteyes.calibration:clean_irf",
    f"{_alignment}.IRF_from_data_deconvolution": (
        "brighteyes.calibration:estimate_irf_from_reference"
    ),
    f"{_alignment}.fit_data_with_ref_or_irf": "brighteyes.calibration:fit_decay",
    f"{_alignment}.fit_model_data": "brighteyes.calibration:irf_convolved_decay",
    f"{_alignment}.estimate_peak_dT_bins": "brighteyes.calibration:estimate_peak_shift",
    f"{_alignment}.perform_fit_data": "brighteyes.calibration:fit_decay_to_irf",
    f"{_alignment}.generate_fit_maps": "brighteyes.calibration:fit_lifetime_maps",
    f"{_legacy}:MCSMetadata.Print": "brighteyes.io:MCSMetadata.__str__",
    "s2ism.s2ism:amd_update_fft": (
        "brighteyes.imaging.s2ism._reconstruct:_expectation_maximization_step"
    ),
    "s2ism.s2ism:amd_stop": "brighteyes.imaging.s2ism._reconstruct:_update_convergence",
    f"{_detector}:rect_grid": "brighteyes.imaging.psf._detector:_rectangular_grid",
    f"{_detector}:hex_grid": "brighteyes.imaging.psf._detector:_hexagonal_grid",
    f"{_detector}:pinhole_array": "brighteyes.imaging.psf._detector:_place_pinholes",
    f"{_detector}:transform_detector": (
        "brighteyes.imaging.psf._detector:_transform_detector"
    ),
    f"{_grid}.pxsizex": "brighteyes.imaging.psf:GridParameters.pixel_size",
    f"{_grid}.pxsizez": "brighteyes.imaging.psf:GridParameters.plane_spacing",
    f"{_grid}.Nx": "brighteyes.imaging.psf:GridParameters.pixel_count",
    f"{_grid}.Nz": "brighteyes.imaging.psf:GridParameters.plane_count",
    f"{_grid}.pxpitch": "brighteyes.imaging.psf:GridParameters.detector_pitch",
    f"{_grid}.pxdim": "brighteyes.imaging.psf:GridParameters.detector_pixel_size",
    f"{_grid}.N": "brighteyes.imaging.psf:GridParameters.detector_size",
    f"{_grid}.M": "brighteyes.imaging.psf:GridParameters.magnification",
    f"{_grid}.rangex": "brighteyes.imaging.psf:GridParameters.field_of_view",
    f"{_grid}.rangez": "brighteyes.imaging.psf:GridParameters.axial_range",
    f"{_grid}.Nch": "brighteyes.imaging.psf:GridParameters.channel_count",
    f"{_settings}.n": "brighteyes.imaging.psf:SimulationSettings.refractive_index",
    f"{_settings}.wl": "brighteyes.imaging.psf:SimulationSettings.wavelength",
    f"{_settings}.h": "brighteyes.imaging.psf:SimulationSettings.aperture_radius",
    f"{_settings}.w0": "brighteyes.imaging.psf:SimulationSettings.beam_radius",
    f"{_settings}.gamma": (
        "brighteyes.imaging.psf:SimulationSettings.polarization_amplitude"
    ),
    f"{_settings}.beta": "brighteyes.imaging.psf:SimulationSettings.polarization_phase",
    f"{_settings}.I0": "brighteyes.imaging.psf:SimulationSettings.intensity",
    f"{_settings}.mask_sampl": (
        "brighteyes.imaging.psf:SimulationSettings.mask_sampling"
    ),
    f"{_settings}.sted_sat": (
        "brighteyes.imaging.psf:SimulationSettings.sted_saturation"
    ),
    f"{_settings}.sted_pulse": (
        "brighteyes.imaging.psf:SimulationSettings.sted_pulse_width"
    ),
    f"{_settings}.sted_tau": "brighteyes.imaging.psf:SimulationSettings.sted_lifetime",
    f"{_settings}.abe_index": (
        "brighteyes.imaging.psf:SimulationSettings.aberration_indices"
    ),
    f"{_settings}.abe_ampli": (
        "brighteyes.imaging.psf:SimulationSettings.aberration_amplitudes"
    ),
    f"{_settings}.f": "brighteyes.imaging.psf:SimulationSettings.focal_length",
    f"{_settings}.alpha": "brighteyes.imaging.psf:SimulationSettings.aperture_angle",
    f"{_tubulin_settings}.xy_pixel_size": (
        "brighteyes.imaging.simulator:TubulinSettings.pixel_size"
    ),
    f"{_tubulin_settings}.xy_dimension": (
        "brighteyes.imaging.simulator:TubulinSettings.image_size"
    ),
    f"{_tubulin_settings}.xz_dimension": (
        "brighteyes.imaging.simulator:TubulinSettings.plane_count"
    ),
    f"{_tubulin_settings}.z_pixel": (
        "brighteyes.imaging.simulator:TubulinSettings.plane_spacing"
    ),
    f"{_tubulin_settings}.n_filament": (
        "brighteyes.imaging.simulator:TubulinSettings.filament_count"
    ),
    f"{_tubulin_settings}.radius_filament": (
        "brighteyes.imaging.simulator:TubulinSettings.filament_radius"
    ),
    f"{_tubulin_settings}.intensity_filament": (
        "brighteyes.imaging.simulator:TubulinSettings.filament_intensity_range"
    ),
    "birfi.birfi:Birfi.plot_raw_and_fit": "brighteyes.plotting:plot_birfi_fit",
    "birfi.birfi:Birfi.plot_forward_model": (
        "brighteyes.plotting:plot_birfi_forward_model"
    ),
}
_PHASOR_FOLD = (
    "phasor now divides after the FFT; pinned by tests/data/phase2/phasors.npz"
)
_flim_data = "brighteyes_flism.flism_data:FlimData"
_SPELLED_OUT = "fields are spelled out; printed with print(obj)"
retired: dict[str, str] = {
    "brighteyes_flism.tools_phasor:calculate_phasor_on_img": (
        "returns the complex phasor of each pixel, where the original kept "
        "the real part repeated along the time axis; pinned by the pixel "
        "phasors of tests/data/phase3/phasor-map.npz"
    ),
    f"{_flim_data}.calculate_phasor_global": _PHASOR_FOLD,
    f"{_flim_data}.calculate_phasor_global_irf": _PHASOR_FOLD,
    f"{_flim_data}.calculate_phasor_laser": _PHASOR_FOLD,
    f"{_flim_data}.calculate_phasor_laser_irf": _PHASOR_FOLD,
    "brighteyes_flism.tools_phasor:calculate_irf_correction": _PHASOR_FOLD,
    "brighteyes_flism.tools_phasor:calculate_phasor": _PHASOR_FOLD,
    f"{_alignment}.phasor_delay_from_hist": _PHASOR_FOLD,
    "brighteyes_flism.tools_phasor:linear_shift": (
        "wraps to bin 0 instead of clamping at the last bin"
    ),
    "brighteyes_flism.tools_phasor:sum_adjacent_pixel": (
        "sums every pixel of each block, not only the diagonal"
    ),
    f"{_calibrator}:H5OutputBuilder.create_sum": (
        "removed with the other deprecated aliases of the output builder"
    ),
    f"{_grid}.Print": _SPELLED_OUT,
    f"{_settings}.Print": _SPELLED_OUT,
    f"{_estimator}:GridFinder.Print": _SPELLED_OUT,
}
_STED_RUNS = (
    "the STED branch runs now, where the original raises; "
    "pinned by test_sted_narrows_the_excitation"
)
_IN_ORDER = (
    "birfi runs its steps in order and the figures take its result, "
    "so no step can run before the one it needs"
)
_birfi = "birfi.birfi:Birfi"
retired_cases: dict[str, str] = {
    f"{_estimator}:psf_estimator_from_data[STED fails]": _STED_RUNS,
    f"{_estimator}:find_out_of_focus_from_param[STED fails]": _STED_RUNS,
    f"{_estimator}:conditioning[STED fails]": _STED_RUNS,
    f"{_birfi}[fit_exponential: before the interval fails]": _IN_ORDER,
    f"{_birfi}[generate_data_fit: before the fit fails]": _IN_ORDER,
    f"{_birfi}[generate_kernel: before the fit fails]": _IN_ORDER,
    f"{_birfi}[richardson_lucy_deconvolution: before the kernel fails]": _IN_ORDER,
    f"{_birfi}.plot_forward_model[before the deconvolution fails]": _IN_ORDER,
    f"{_birfi}.plot_raw_and_fit[before the fit fails]": _IN_ORDER,
}


def _keyword(
    old: str, new: str, values: Mapping[Any, Any] | None = None
) -> Callable[[Any], Any]:
    """Return an adapter that passes the keyword `old` to the moved function as `new`.

    A value found in `values` is replaced by the value it maps to. The adapter
    keeps the module and name of the function it wraps, which some cases read.
    """

    def adapt(function: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            if old in kwargs:
                value = kwargs.pop(old)
                kwargs[new] = (values or {}).get(value, value)
            return function(*args, **kwargs)

        return call

    return adapt


def _without(*names: str) -> Callable[[Any], Any]:
    """Return an adapter that drops the keywords `names` before the moved call.

    The adapter keeps the module and name of the function it wraps, which some
    cases read.
    """

    def adapt(function: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(function)
        def call(*args: Any, **kwargs: Any) -> Any:
            for name in names:
                kwargs.pop(name, None)
            return function(*args, **kwargs)

        return call

    return adapt


def _on_cpu(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return an adapter that runs the moved function on the CPU, as the old one ran."""

    @wraps(function)
    def call(*args: Any, **kwargs: Any) -> Any:
        return function(*args, **kwargs, device="cpu")

    return call


def _depth_and_psf(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return an adapter that drops `graph` and the discrepancy curve.

    The out-of-focus search returns the curve as a third value, which the old
    code drew when `graph` was true instead.
    """

    @wraps(function)
    def call(*args: Any, graph: bool = False, **kwargs: Any) -> Any:
        depth, psf, _ = function(*args, **kwargs)
        return depth, psf

    return call


def _without_graph(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return an adapter that drops `graph`, also when passed fourth."""

    @wraps(function)
    def call(correlation: Any, gridpar: Any, mode: str, graph: bool = False) -> Any:
        return function(correlation, gridpar, mode)

    return call


def _stepwise(function: Callable[..., Any]) -> type:
    """Return a class that runs the steps of `function` one call at a time.

    BIRFI was a class whose methods ran its steps and kept their results; the
    class this returns calls the step functions of `birfi` the same way and
    keeps the same attributes, and its `run` calls `birfi` itself.
    """
    steps = import_module(function.__module__)

    class Birfi:
        def __init__(self, data: Any, dt: float = 1.0, device: Any = "auto") -> None:
            self.device = select_device(device)
            self.data, self.time = steps._prepare(data, dt, self.device)
            self.dt = dt
            self.num_samples, self.num_channels = self.data.shape
            self.t0: Any = None
            self.t1: Any = None
            self.params: Any = None
            self.data_fit: Any = None
            self.kernel: Any = None
            self.irf: Any = None

        def find_t0_t1(self, *args: Any, **options: Any) -> None:
            self.t0, self.t1 = steps._find_decay_bounds(
                self.data, self.dt, *args, **options
            )

        def fit_exponential(self, *args: Any, **options: Any) -> None:
            self.params = steps._fit_exponential(
                self.data, self.time, self.dt, self.t0, self.t1, *args, **options
            )

        def generate_data_fit(self) -> None:
            self.data_fit = steps._generate_fit(
                self.data, self.time, self.dt, self.t0, self.params
            )

        def generate_kernel(self) -> None:
            self.kernel = steps._generate_kernel(self.time, self.params)

        def richardson_lucy_deconvolution(self, *args: Any, **options: Any) -> None:
            self.irf = steps._deconvolve(
                self.data, self.kernel, self.params, *args, **options
            )

        def run(self, **options: Any) -> Any:
            result = function(self.data, self.dt, self.device, **options)
            self.t0, self.t1 = result.t0, result.t1
            self.params, self.data_fit = result.parameters, result.fit
            self.kernel, self.irf = result.kernel, result.irf
            return result.irf

    return Birfi


def _alias(name: str) -> property:
    """Return a property that reads and sets the attribute `name`."""

    def read(self: object) -> Any:
        return getattr(self, name)

    def write(self: object, value: Any) -> None:
        setattr(self, name, value)

    return property(read, write)


def _old_fields(old_class: str) -> Callable[[Any], Any]:
    """Return an adapter that builds the moved class under the names of `old_class`.

    Its instances are of a subclass on which each old name of a field or a
    property reads and sets the renamed one, so code written for the old
    class runs on them, and the constructor takes the old keywords.
    """

    def adapt(cls: type) -> Callable[..., Any]:
        prefix = f"{old_class}."
        renames = {
            old.removeprefix(prefix): new.rpartition(".")[2]
            for old, new in members.items()
            if old.startswith(prefix)
        }
        view = type(
            cls.__name__, (cls,), {old: _alias(new) for old, new in renames.items()}
        )

        def build(**fields: Any) -> Any:
            return view(
                **{renames.get(name, name): value for name, value in fields.items()}
            )

        return build

    return adapt


def _given_stack(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return an adapter that passes the grid and the PSF stack by keyword.

    It drops `graph` and the discrepancy curve, as `_depth_and_psf` does.
    """

    @wraps(function)
    def call(
        gridPar: Any, input_psf: Any, mode: str = "Pearson", graph: bool = False
    ) -> Any:
        depth, psf, _ = function(grid=gridPar, input_psf=input_psf, mode=mode)
        return depth, psf

    return call


def _single_plane(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return an adapter that simulates the plane `z_shift`, in the old order."""

    @wraps(function)
    def call(
        gridPar: Any,
        exPar: Any,
        emPar: Any,
        n_photon_excitation: int = 1,
        stedPar: Any = None,
        z_shift: float = 0,
        spad: Any = None,
        normalize: bool = True,
        process: str = "auto",
        output: str = "numpy",
    ) -> Any:
        return function(
            gridPar,
            exPar,
            emPar,
            stedPar,
            spad,
            n_photon_excitation,
            normalize=normalize,
            device=process,
            output=output,
            plane=z_shift,
        )

    return call


def _fixed_width(function: Callable[..., Any]) -> Callable[..., Any]:
    """Return an adapter that passes the background width as `sigma_B`.

    The merged pixel fit returns the width as its third value, which the fit
    with a fixed width did not return.
    """

    @wraps(function)
    def call(F: Any, sigma_A: float, sigma_B: float, threshold: float = 0) -> Any:
        background, signal, _, r2 = function(
            F, sigma_A, sigma_B=sigma_B, threshold=threshold, device="cpu"
        )
        return background, signal, r2

    return call


adapters: dict[str, Callable[[Any], Any]] = {
    "brighteyes_ism.analysis.FRC_lib:hann2d": lambda new: (
        lambda width, height=None: new((width if height is None else height, width))
    ),
    "brighteyes_ism.simulation.PSF_sim:SPAD_PSF_2D": _single_plane,
    _grid: _old_fields(_grid),
    _settings: _old_fields(_settings),
    _tubulin_settings: _old_fields(_tubulin_settings),
    "brighteyes_ism.simulation.PSF_sim:SPAD_PSF_3D": _keyword("process", "device"),
    "s2ism.s2ism:batch_reconstruction": _keyword("process", "device"),
    "s2ism.s2ism:max_likelihood_reconstruction": _keyword("process", "device"),
    f"{_alignment}.sum_channel_applying_shifts": lambda new: _keyword(
        "backend", "device", {"numpy": "cpu", "np": "cpu"}
    )(_without("show_progress")(new)),
    f"{_alignment}.generate_fit_maps": _without("show_progress"),
    f"{_calibrator}:H5OutputBuilder": _without("shifted_sum_show_progress"),
    f"{_legacy}:MCSMetadata": lambda new: (
        lambda handle: load_legacy_metadata(handle.filename)
    ),
    f"{_legacy}:metadata": lambda new: (
        lambda handle: load_legacy_metadata(handle.filename)
    ),
    f"{_legacy}:MCSMetadata.Print": lambda new: wraps(new)(
        lambda metadata: print(new(metadata))
    ),
    f"{_legacy}:metadata_print": lambda new: lambda path: print(new(path)),
    f"{_reader}:load_default_irf": lambda new: (
        lambda source, **options: new(source, "irf", **options)
    ),
    f"{_reader}:load_default_ref": lambda new: (
        lambda source, **options: new(source, "reference", **options)
    ),
    "brighteyes_ism.analysis.FocusISM_lib:pixel_fit_1": _fixed_width,
    "brighteyes_ism.analysis.FocusISM_lib:pixel_fit_2": _on_cpu,
    "brighteyes_ism.analysis.Deconv_lib:MultiImg_RL_FFT": _on_cpu,
    "brighteyes_ism.analysis.FocusISM_lib:focusISM": lambda new: _without(
        "parallelize"
    )(_on_cpu(new)),
    "birfi.birfi:Birfi": _stepwise,
    "brighteyes_flism.tools_phasor:align_decays": lambda new: (
        lambda data_4D, shift_vec: new(data_4D.sum((0, 1)), shift_vec)
    ),
    f"{_detector}:circle": lambda new: lambda n, radius: new(n, radius, "circle"),
    f"{_detector}:square": lambda new: lambda n, length: new(n, length / 2, "square"),
    f"{_detector}:hexagon": lambda new: lambda n, radius: new(n, radius, "hexagon"),
    f"{_detector}:hex_to_airy": lambda new: lambda s: new(s, "airyscan"),
    f"{_detector}:airy_to_hex": lambda new: lambda s: new(s, "hexagonal"),
    f"{_estimator}:find_out_of_focus": _given_stack,
    f"{_estimator}:find_out_of_focus_from_param": _depth_and_psf,
    f"{_estimator}:find_max_discrepancy": _without_graph,
}
