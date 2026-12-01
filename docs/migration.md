# Moving from the original packages

brighteyes replaces six separate packages: BrightEyes-ISM (`brighteyes_ism`),
s2ISM (`s2ism`), birfi (`birfi`), BrightEyes-FLISM (`brighteyes_flism`),
BrightEyes-MCS-Reader (`brighteyes_mcs_reader`) and BrightEyes-MCS-DataPrep
(`brighteyes_mcs_dataprep`). Code written for them keeps working after you
change its imports, because most functions and classes kept their names,
arguments and defaults. The sections below list the ones that did not.

A plain install gives the imaging and the MCS support together. The `imaging`
and `mcs` extras that earlier versions of brighteyes needed are gone, so drop
them from your install commands and requirements:

```text
pip install brighteyes
```

## Change the imports

Each module of BrightEyes-ISM and s2ISM now lives at one of the import paths
below. Import its names from that path exactly, for example
`from brighteyes.imaging.extraction.apr import APR`, and not from the private
files inside it, which may change.

| Original module | New import |
| --- | --- |
| `brighteyes_ism.analysis.APR_lib` | `brighteyes.imaging.extraction.apr` |
| `brighteyes_ism.analysis.FocusISM_lib` | `brighteyes.imaging.extraction.focus_ism` |
| `brighteyes_ism.analysis.Deconv_lib` | `brighteyes.imaging.extraction.deconv.ism` |
| `brighteyes_ism.analysis.FRC_lib` | `brighteyes.imaging.utils` |
| `brighteyes_ism.analysis.Tools_lib` | `brighteyes.imaging.utils` |
| `brighteyes_ism.analysis.Graph_lib` | `brighteyes.imaging.plotting` |
| `brighteyes_ism.simulation.detector` | `brighteyes.imaging.psf.sim` |
| `brighteyes_ism.simulation.PSF_sim` | `brighteyes.imaging.psf.sim` |
| `brighteyes_ism.simulation.simulator` | `brighteyes.imaging.simulator` |
| `brighteyes_ism.simulation.Tubulin_sim` | `brighteyes.imaging.simulator` |
| `brighteyes_ism.simulation.utils` (`partial_convolution`) | `brighteyes.common` |
| `brighteyes_ism.dataio` | `brighteyes.imaging.io` |
| `s2ism.s2ism` | `brighteyes.imaging.extraction.deconv.s2ism` |
| `s2ism.s2ism` (`partial_convolution_rfft`) | `brighteyes.common` |
| `s2ism.dataio` | `brighteyes.imaging.extraction.deconv.s2ism` |
| `s2ism.psf_estimator` | `brighteyes.imaging.psf.finder.psf_estimator` |
| `s2ism.mag_finder` | `brighteyes.imaging.psf.finder.mag_finder` |
| `s2ism.shift_vectors_minimizer` | `brighteyes.imaging.psf.finder.shift_vectors_minimizer` |
| `s2ism.misalignment` | `brighteyes.imaging.psf.finder.misalignment` |

The BIRFI, FLISM and MCS packages kept their module layout, so only the package
prefix changes and the modules keep their names: `birfi` becomes
`brighteyes.imaging.birfi`, `brighteyes_flism` becomes
`brighteyes.imaging.flism`, `brighteyes_mcs_reader` becomes
`brighteyes.mcs.reader` and `brighteyes_mcs_dataprep` becomes
`brighteyes.mcs.dataprep`. For example, `from birfi.birfi import Birfi` becomes
`from brighteyes.imaging.birfi.birfi import Birfi`. The helpers these modules
shared, such as the padding, phasor and lifetime functions, moved from them to
`brighteyes.common`, as the section on shared helpers below lists. So
`brighteyes.imaging.birfi.utils` keeps only `plot_dataset`, and
`brighteyes_mcs_dataprep.tools_phasor` has no counterpart in brighteyes,
because all of its functions moved.

A script that used the ISM and s2ISM packages changes like this:

```python
# Before
import brighteyes_ism.analysis.APR_lib as apr
import brighteyes_ism.analysis.FRC_lib as frc
import s2ism.s2ism as s2

# After
from brighteyes.imaging import utils as frc
from brighteyes.imaging.extraction import apr
from brighteyes.imaging.extraction.deconv import s2ism as s2
```

The calls that follow, such as `apr.APR(...)`, `frc.FRC(...)` and
`s2.max_likelihood_reconstruction(...)`, stay the same.

## Shared helpers in `brighteyes.common`

The original packages each carried their own copy of a few helpers, such as
padding a tensor or convolving along named axes. brighteyes keeps one copy of
each in `brighteyes.common`, together with the lifetime and phasor functions
that calibration, FLISM and BIRFI all use. Every name in the tables below now
comes from there, for example
`from brighteyes.common import partial_convolution`. A function listed under a
new name takes the same arguments as before unless a table says otherwise.

| Original | New |
| --- | --- |
| `birfi.utils.partial_convolution` | `partial_convolution` |
| `brighteyes_flism.tools_phasor.partial_convolution_fft` | `partial_convolution` |
| `Alignment.partial_convolution_fft` | `partial_convolution` |
| `birfi.utils.pad_tensor`, `brighteyes_flism.tools_phasor.pad_tensor`, `Alignment.pad_tensor` | `pad_tensor` |
| `birfi.utils.median_filter`, `brighteyes_flism.tools_phasor.torch_median_filter`, `Alignment.median_filter` | `median_filter` |
| `Deconv_lib.PadDataset` | `pad_spatial` |
| `Deconv_lib.UnpadDataset` | `unpad_spatial` |
| `Tools_lib.Reorder` | `reorder_axes` |
| `Tools_lib.CropEdge` | `crop_edges` |
| `Tools_lib.DownSample` | `downsample` |
| `Tools_lib.UpSample` | `upsample` |
| `brighteyes_flism.graph_tools.crop_2d` | `crop_border` |
| `brighteyes_flism.graph_tools.normalize_histogram`, `brighteyes_mcs_dataprep.graph.normalize_histogram` | `normalize_histogram` |
| `brighteyes_flism.tools_phasor.flatten_and_remove_nan` | `flatten_finite` |
| `Alignment.to_numpy_1d`, `Alignment.hist_for_plot` | `as_numpy` |
| `Alignment.to_torch_1d` | `as_tensor` |
| `Alignment.centroid` | `centroid` |
| `Alignment.linear_shift`, `brighteyes_flism.tools_phasor.linear_shift` | `shift_linear` |
| `brighteyes_flism.tools_phasor.sum_adjacent_pixel` | `bin_pixels` |
| `APR_lib.hann2d`, `FRC_lib.hann2d` | `hann_window_2d`, which takes one `(rows, columns)` tuple |
| `FRC_lib.radial_profile` | `radial_profile` |
| `FRC_lib.smooth` | `smooth` |
| `Tools_lib.sigmoid` | `radial_sigmoid` |
| `brighteyes_flism.tools_phasor.fourier_shift` | `shift_fourier` |

Two of the merged helpers give different numbers from the copy they replace.
`shift_linear` keeps the body of `Alignment.linear_shift`, which treats the
histogram as periodic: a bin shifted in across the start interpolates between
the last bin and the first. FLISM's `linear_shift` interpolated the last bin
with itself there, so for a fractional shift one bin differs; without
`cyclic`, FLISM's copy repeated the edge values, where `shift_linear` fills
them with 0. `bin_pixels` sums every pixel of each block, where
`sum_adjacent_pixel` added only the pixels on the block's diagonal, and it
crops each spatial axis to a multiple of the block size by its own length. It
returns integer counts narrower than 64 bits as 64-bit integers, so a block of
`uint8` counts no longer wraps around at 255.
`shift_fourier` also accepts a 1D histogram, which made `fourier_shift` raise
`NameError`.

The two `hann2d` functions took their size in different forms, and
`hann_window_2d` takes the number of rows first in one tuple:

```python
# Before
window = FRC_lib.hann2d(width, height)
window = APR_lib.hann2d(image.shape)

# After
window = hann_window_2d((height, width))
window = hann_window_2d(image.shape[:2])
```

The decay models, lifetime estimators, phasor functions and Gaussian fits
moved to `brighteyes.common` as well:

| Original | New |
| --- | --- |
| `birfi.utils.generate_truncated_exponential` | `truncated_exponential` |
| `birfi.utils.estimate_lifetime` | `estimate_lifetime_from_centroid` |
| `brighteyes_flism.tools_phasor.estimate_lifetime_from_birfi`, `brighteyes_mcs_dataprep.tools_phasor.estimate_lifetime_from_birfi` | `estimate_lifetime_from_decay_window` |
| `brighteyes_flism.tools_phasor.estimate_lifetime_from_log`, `brighteyes_mcs_dataprep.tools_phasor.estimate_lifetime_from_log` | `estimate_lifetime_from_log_fit` |
| `brighteyes_flism.tools_phasor.estimate_lifetime_from_circmean`, `brighteyes_mcs_dataprep.tools_phasor.estimate_lifetime_from_circmean` | `estimate_lifetime_from_circular_mean` |
| `brighteyes_flism.tools_phasor.periodic_single_exponential_model` | `centered_periodic_exponential` |
| `Alignment.model_data` | `periodic_exponential_decay` |
| `Alignment.rectangular_IRF` | `rectangular_irf` |
| `Alignment.curve_fit_circular` | `curve_fit_circular` |
| `Alignment.fit_maps_to_stack` | `lifetime_maps_to_stack` |
| `Alignment.phasor_delay_from_hist` | `phasor_delay` |
| `brighteyes_flism.graph_tools.threshold_lifetime_map` | `threshold_lifetime_map` |
| `brighteyes_flism.graph_tools.weighted_lifetime_stats`, `brighteyes_mcs_dataprep.graph.weighted_lifetime_stats` | `weighted_lifetime_statistics` |
| `brighteyes_flism.tools_phasor.phasor` | `phasor` |
| `brighteyes_flism.tools_phasor.calculate_phasor` | `phasor`, see below |
| `brighteyes_flism.tools_phasor.calculate_irf_correction` | `irf_phase_correction` |
| `brighteyes_flism.tools_phasor.correct_phasor` | `correct_phasor` |
| `brighteyes_flism.tools_phasor.correction_phasor` | `phasor_correction` |
| `brighteyes_flism.tools_phasor.calculate_phasor_on_img` | `phasor_map` |
| `brighteyes_flism.tools_phasor.calculate_tau_phi` | `tau_phi` |
| `brighteyes_flism.tools_phasor.calculate_tau_m` | `tau_m` |
| `brighteyes_flism.tools_phasor.calculate_m_phi_tau_phi_tau_m` | `phasor_lifetimes` |
| `brighteyes_flism.tools_phasor.g0s0_to_m_phi` | `phasor_to_polar` |
| `brighteyes_flism.tools_phasor.m_phi_to_g0s0` | `polar_to_phasor` |
| `brighteyes_flism.tools_phasor.m_phi_to_complex` | `polar_to_complex` |
| `brighteyes_flism.tools_phasor.threshold_intensity` | `threshold_intensity` |
| `brighteyes_flism.tools_phasor.threshold_phasor` | `threshold_phasor` |
| `brighteyes_flism.tools_phasor.median_phasors` | `median_filter_phasors` |
| `s2ism.misalignment.gaussian_2d` | `gaussian_2d` |
| `s2ism.misalignment.gaussian_fit` | `fit_gaussian_2d` |
| `FocusISM_lib.gaussian` | `normalized_gaussian_2d` |
| `Tools_lib.GaussMultVar` | `multivariate_gaussian` |

`s2ism.misalignment.residuals` is no longer public; `fit_gaussian_2d` still
uses it.

Every phasor now comes from `phasor`, which divides by the total count after
the Fourier transform. `calculate_phasor` divided before it, so the phasors of
`calculate_phasor`, `calculate_irf_correction`, `phasor_delay` and the
`FlimData` phasor methods can change in the last bit. Four other changes
follow from the merge:

- `phasor` takes the time axis last by default, where `calculate_phasor` took
  a 2D stack as (time, channel). Pass `time_axis=0` for such a stack.
  `calculate_phasor` also defaulted to `threshold=1`, and `phasor` to
  `threshold=0`.
- One histogram gives a 0-d array, where `calculate_phasor` returned a complex
  scalar. `phasor_delay` returns its phasor as a 0-d array too, and so do
  the laser phasor methods of `FlimData`, so a check such as
  `isinstance(value, complex)` is now false for them.
- `phasor` computes in the precision of its input, so a `float32` histogram
  gives `complex64` phasors. `calculate_phasor` converted its input to
  `float64` first; pass `histograms.astype(float)` to keep that.
- A histogram with no counts gives NaN in every shape, without a divide
  warning. `calculate_phasor` gave 0 for such a channel of a (time, channel)
  stack at `threshold=0`.

```python
# Before
phasors = calculate_phasor(histograms)  # histograms of shape (time, channel)

# After
phasors = phasor(histograms, threshold=1, time_axis=0)
```

`phasor` with a `time_axis` other than the last now transforms along that
axis; the original transformed the wrong axis there.

The packages `brighteyes_flism` and `brighteyes_mcs_dataprep` also exported
some of these names at their top level, such as `centroid`, `linear_shift`,
`calculate_tau_phi` and `normalize_histogram`. Those names come from
`brighteyes.common` as well.

## Choose the device

Every function that runs on torch now takes a `device` argument, and
`brighteyes.common.select_device` reads it the same way everywhere. `"auto"`,
the default, runs on the first CUDA device when torch finds one and on the CPU
otherwise, without a warning. `"cpu"` runs on the CPU, `"gpu"` or `"cuda"`
runs on the first CUDA device, and a name with an index such as `"cuda:1"`
runs on that CUDA device. A name for a CUDA device raises `RuntimeError` on a
machine without CUDA. Any other string raises `ValueError`, and a
`torch.device` is used as given.

The arguments it replaces had several names, and each read its value its own
way:

| Function | Before | After |
| --- | --- | --- |
| `max_likelihood_reconstruction`, `batch_reconstruction` | `process="gpu"`, which fell back to the CPU without CUDA, and any other string ran on the CPU | `device="auto"` |
| `SPAD_PSF_3D`, `SPAD_PSF_2D` | `process="gpu"`, read the same way | `device="auto"` |
| `Birfi` | `device=None`, or any device name torch accepts, such as `"mps"` | `device="auto"`, or a `torch.device` for a device other than the CPU and CUDA |
| `Alignment.sum_channel_applying_shifts` | `backend="auto"`, which warned when it fell back to the CPU, ignored case and surrounding spaces, and took `"numpy"` and `"np"` as names of the CPU | `device="auto"` |

A call that passed `process="gpu"` to keep the reconstruction on the GPU when
one is present passes `device="auto"`, because `device="gpu"` now stops on a
machine without CUDA. A call that passed `backend="numpy"` or `backend="np"`
passes `device="cpu"`, and so does an `H5OutputBuilder` given
`shifted_sum_backend="numpy"`. The builder checks `shifted_sum_backend` when
it is created, so a name such as `"numpy"` or `"GPU"` raises `ValueError`, and
`"gpu"` on a machine without CUDA raises `RuntimeError`, before `build` changes
any file:

```python
# Before
s2.max_likelihood_reconstruction(dset, psf, process="cpu")
Alignment.sum_channel_applying_shifts(data, shifts, backend="numpy")

# After
s2.max_likelihood_reconstruction(dset, psf, device="cpu")
Alignment.sum_channel_applying_shifts(data, shifts, device="cpu")
```

s2ISM still moves a reconstruction to the CPU when the GPU runs out of
memory, as before.

## Removed functions

These functions had no callers in the packages, their examples or their
documentation, and were removed. Code that needs one of them has to keep its
own copy. No other function or class was removed from the package versions
brighteyes was built from; functions the original packages added later are not
included.

- From `Deconv_lib`: `FRC_MultiImg_RL_FFT`, `FRC_MultiImg_RL_FFT_2`,
  `MultiImg_RL_FFT_2`, `PSF_FRC`, `convolution_matrix`, `deconv_RL_FFT`,
  `deconv_Wiener`, `deconv_Wiener_FFT`, `disk2d` and `gauss2d`. The module
  keeps `MultiImg_RL_FFT`, and `PadDataset` and `UnpadDataset` moved to
  `brighteyes.common`.
- From `Tools_lib`: `ArgMaxND`, `FWHM`, `RadialSpectrum`, `check_saturation`,
  `fit_to_gaussian`, `low_pass`, `normalized_absolute_difference` and
  `point_cloud_from_img`.
