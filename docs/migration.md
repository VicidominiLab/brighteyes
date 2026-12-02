# Moving from the original packages

brighteyes replaces six separate packages: BrightEyes-ISM (`brighteyes_ism`),
s2ISM (`s2ism`), birfi (`birfi`), BrightEyes-FLISM (`brighteyes_flism`),
BrightEyes-MCS-Reader (`brighteyes_mcs_reader`) and BrightEyes-MCS-DataPrep
(`brighteyes_mcs_dataprep`). Their code moved into a few packages sorted by
what it does, and their names now follow one style: functions in
`snake_case`, usually starting with what they do, classes in `PascalCase`, and
words spelled out apart from the terms of the field, such as PSF, IRF, APR,
FRC and FLIM. Code written for the original packages therefore changes its
imports and most of its calls. A function listed below under a new name takes
the same arguments as before unless the text says otherwise.

## Install

A plain install gives the imaging and the MCS support together. The `imaging`
and `mcs` extras that earlier versions of brighteyes needed are gone, so drop
them from your install commands and requirements:

```text
pip install brighteyes
```

The original packages installed matplotlib, but a plain install of brighteyes
does not, because only the figures in `brighteyes.plotting` need it. Install
the `plot` extra when your code draws them:

```text
pip install "brighteyes[plot]"
```

Without the extra, importing `brighteyes.plotting` raises an `ImportError`
that names it.

## Change the imports

Every module of the original packages now lives in one of the packages
below. Import each name from the package, for example
`from brighteyes.imaging.apr import apr`, and not from the private files
inside it, which may change.

| Original module | New import |
| --- | --- |
| `brighteyes_ism.analysis.APR_lib` | `brighteyes.imaging.apr` |
| `brighteyes_ism.analysis.FocusISM_lib` | `brighteyes.imaging.focus_ism` |
| `brighteyes_ism.analysis.Deconv_lib` | `brighteyes.imaging.deconvolution` |
| `brighteyes_ism.analysis.FRC_lib` | `brighteyes.imaging.frc` |
| `brighteyes_ism.analysis.Tools_lib` | `brighteyes.imaging`, `brighteyes.imaging.s2ism` and `brighteyes.common` |
| `brighteyes_ism.analysis.Graph_lib` | `brighteyes.plotting` |
| `brighteyes_ism.simulation.detector`, `brighteyes_ism.simulation.PSF_sim` | `brighteyes.imaging.psf` |
| `brighteyes_ism.simulation.simulator`, `brighteyes_ism.simulation.Tubulin_sim` | `brighteyes.imaging.simulator` |
| `brighteyes_ism.simulation.utils` | `brighteyes.common` |
| `brighteyes_ism.dataio`, `s2ism.dataio` | `brighteyes.io` |
| `s2ism.s2ism` | `brighteyes.imaging.s2ism` |
| `s2ism.psf_estimator`, `s2ism.mag_finder`, `s2ism.shift_vectors_minimizer`, `s2ism.misalignment` | `brighteyes.imaging.psf` |
| `birfi.birfi` | `brighteyes.imaging.birfi` |
| `birfi.utils` | `brighteyes.common` and `brighteyes.plotting` |
| `brighteyes_flism.flism_data`, `brighteyes_flism.tools_phasor` | `brighteyes.imaging.flism`, `brighteyes.common` and `brighteyes.plotting` |
| `brighteyes_flism.graph_tools` | `brighteyes.common`, `brighteyes.io` and `brighteyes.plotting` |
| `brighteyes_mcs_reader.reader`, `brighteyes_mcs_reader.reader_legacy` | `brighteyes.io` |
| `brighteyes_mcs_dataprep` | `brighteyes.calibration`, `brighteyes.io`, `brighteyes.common` and `brighteyes.plotting` |

The helpers that several of the original packages carried, such as padding a
tensor, the phasors and the lifetime estimators, moved to `brighteyes.common`,
and every figure moved to `brighteyes.plotting`. So `birfi.utils`,
`brighteyes_flism.graph_tools` and `brighteyes_mcs_dataprep.tools_phasor`
have no counterpart in brighteyes, because all of their functions moved.
`brighteyes.datasets.fetch` kept its name.

A script that used the ISM and s2ISM packages changes like this:

```python
# Before
import brighteyes_ism.analysis.APR_lib as apr
import brighteyes_ism.analysis.FRC_lib as frc
import brighteyes_ism.simulation.PSF_sim as sim
import s2ism.psf_estimator as est
import s2ism.s2ism as s2
from brighteyes_ism.analysis.Graph_lib import ShowImg

shift, reassigned = apr.APR(dset, 10, 12, pxsize=pxsize)
resolution = frc.FRC_resolution(image_even, image_odd, px=pxsize)[0]
grid = sim.GridParameters()
grid.pxsizex = pxsize
excitation = sim.simSettings(wl=640)
emission = sim.simSettings(wl=660)
psf, _, _ = est.psf_estimator_from_data(dset, excitation, emission, grid)
image, *_ = s2.max_likelihood_reconstruction(dset, psf, process="gpu")
ShowImg(image[1], pxsize)

# After
from brighteyes.imaging import apr, frc, psf, s2ism
from brighteyes.plotting import show_image

shift, reassigned = apr.apr(dset, 10, 12, pxsize=pxsize)
resolution = frc.resolution(image_even, image_odd, px=pxsize)[0]
grid = psf.GridParameters(pixel_size=pxsize)
excitation = psf.SimulationSettings(wavelength=640)
emission = psf.SimulationSettings(wavelength=660)
model, _, _ = psf.estimate_psf_from_data(dset, excitation, emission, grid)
image, *_ = s2ism.reconstruct_max_likelihood(dset, model, device="auto")
show_image(image[1], pxsize)
```

## Analyse images with `brighteyes.imaging`

`brighteyes.imaging` holds one package per technique, and the fingerprint of
an ISM dataset, which several of them use, is `brighteyes.imaging.fingerprint`.

### ISM: APR, focusISM and deconvolution

APR, focusISM and the multi-image deconvolution of BrightEyes-ISM each have a
package, whose functions take the same arguments as before:

| Original | New |
| --- | --- |
| `APR_lib.APR` | `brighteyes.imaging.apr.apr` |
| `APR_lib.ShiftVectors` | `brighteyes.imaging.apr.estimate_shift_vectors` |
| `APR_lib.Reassignment` | `brighteyes.imaging.apr.reassign_channels` |
| `FocusISM_lib.focusISM` | `brighteyes.imaging.focus_ism.focus_ism` |
| `FocusISM_lib.FitFingerprint` | `brighteyes.imaging.focus_ism.fit_fingerprint` |
| `FocusISM_lib.fingerprint_model` | `brighteyes.imaging.focus_ism.fingerprint_model` |
| `FocusISM_lib.gaussian_model` | `brighteyes.imaging.focus_ism.two_gaussian_model` |
| `FocusISM_lib.pixel_fit_1`, `FocusISM_lib.pixel_fit_2` | `brighteyes.imaging.focus_ism.fit_pixel`, see below |
| `FocusISM_lib.gaussian` | `brighteyes.common.normalized_gaussian_2d` |
| `FocusISM_lib.Selector` | `brighteyes.plotting.RegionSelector` |
| `Deconv_lib.MultiImg_RL_FFT` | `brighteyes.imaging.deconvolution.richardson_lucy_multi_image` |
| `Tools_lib.fingerprint` | `brighteyes.imaging.fingerprint` |

`richardson_lucy_multi_image` takes a `device` argument, which `select_device`
reads, and convolves in Fourier space one channel at a time. It computes in
double precision whatever the type of the PSFs. `MultiImg_RL_FFT` transformed
a `float32` PSF in single precision, so with such PSFs the two differ by up to
about 1e-6 of each pixel.

The two pixel fits of focusISM became one, `fit_pixel`. It fits the weight
and the width of the background, as `pixel_fit_2` did, unless you pass the
width as `sigma_B`, in which case it fits the weight alone, as `pixel_fit_1`
did. It always returns four values, the background, the focused signal, the
width of the background and the r2 of the fit, so a call of `pixel_fit_1`
takes one more value:

```python
# Before
background, signal, r2 = pixel_fit_1(pixel, sigma_A, sigma_B)
background, signal, width, r2 = pixel_fit_2(pixel, sigma_A)

# After
background, signal, _, r2 = fit_pixel(pixel, sigma_A, sigma_B=sigma_B)
background, signal, width, r2 = fit_pixel(pixel, sigma_A)
```

A pixel whose fit fails now keeps its counts. When the fit does not converge,
or meets a value that is not finite, `fit_pixel` returns the pixel's counts as
background, with a zero signal, a width of 0 and an r2 of 0. `pixel_fit_2`,
the fit that `focusISM` ran, returned the pixel divided by its count there, so
a failed pixel in the background of `focus_ism` now holds its counts where it
held values that summed to 1. `pixel_fit_1` raised the error, which stopped
any loop that called it. Any other error still raises.

`fit_pixel` also raises `ValueError` when `sigma_B_bound` is above
`4 * sigma_A`, the width the free fit starts from. The originals could not
fit any pixel with such a bound and returned each one as background, so
`focus_ism`, which takes `sigma_B_bound` as a multiple of the focused width,
now raises for a value above 4.

`focus_ism` no longer opens a window to select its calibration region by
hand, so `calibration` takes an array and has no default. Draw the region
with `brighteyes.plotting.RegionSelector` and pass the channels inside it as
`calibration`. Every argument after the image is keyword-only, so pass
`sigma_B_bound`, `threshold`, `apr` and `sum_results` by name as well:

```python
# Before
focus, background, ism = focusISM(image)

# After
selector = RegionSelector(image.sum(-1))
(x0, y0), (x1, y1) = selector.coord
focus, background, ism = focus_ism(image, calibration=image[y0:y1, x0:x1])
```

`focus_ism` fits the micro-images 8192 at a time, or 65536 on a CUDA device, with
`brighteyes.common.fit_batched`, on the device its new `device` argument
names, so it no longer takes `parallelize`, which spread the pixels over
joblib threads. Drop it from your calls. `fit_pixel` takes the same `device`
and fits its one pixel with the same batched fit, which is slower than the
old SciPy fit of one pixel, so a loop of `fit_pixel` calls over an image runs
slower than before. Split the image with one `focus_ism` call instead, and
where you keep such a loop, pass `device="cpu"`, so that each pixel is not
copied to a GPU on its own. A pixel whose batched fit does not converge is
fitted again on its own with SciPy's `curve_fit`, as the old functions fitted
every pixel, and keeps its counts as background only when that fit fails too.
The batched fit stops closer to the least-squares minimum than `curve_fit`
did, so a pixel whose cost changes little along the weight or the width of the
background can get a different split than before. It also starts each pixel
twice, from the width the old fit started from and from the lower bound of the
width, and keeps the start that fits the pixel better, so a pixel whose cost
has two minima can end in the deeper one. The batched fit can also reach a
background that is flat across the detector, which `fit_pixel` returns with
an infinite width where the old fit stopped at a large finite one.

### FRC in `brighteyes.imaging.frc`

The Fourier ring correlation is a package of its own, so import it as
`from brighteyes.imaging import frc` and call its functions through it, as
the examples already did with `FRC_lib`. The names no longer repeat the
package's:

| Original | New |
| --- | --- |
| `FRC_lib.FRC` | `frc.curve` |
| `FRC_lib.FRC_resolution` | `frc.resolution` |
| `FRC_lib.timeFRC` | `frc.over_time` |
| `FRC_lib.fixed_threshold` | `frc.fixed_threshold` |
| `FRC_lib.nsigma_threshold` | `frc.sigma_threshold` |
| `FRC_lib.plotFRC` | `brighteyes.plotting.plot_frc` |

The helpers of `FRC_lib`, `hann2d`, `radial_profile` and `smooth`, moved to
`brighteyes.common`, as the section on shared helpers lists.

### s2ISM in `brighteyes.imaging.s2ism`

The names of the three reconstructions of s2ISM now start with the verb:

| Original | New |
| --- | --- |
| `s2ism.s2ism.max_likelihood_reconstruction` | `brighteyes.imaging.s2ism.reconstruct_max_likelihood` |
| `s2ism.s2ism.batch_reconstruction` | `brighteyes.imaging.s2ism.reconstruct_in_batches` |
| `s2ism.s2ism.data_driven_reconstruction` | `brighteyes.imaging.s2ism.reconstruct_data_driven` |
| `Tools_lib.kl_divergence` | `brighteyes.imaging.s2ism.kl_divergence` |
| `s2ism.s2ism.partial_convolution_rfft` | `brighteyes.common.partial_convolution_rfft` |

`amd_update_fft` and `amd_stop` are no longer public, because they are inner
steps of `reconstruct_max_likelihood`. The file helpers of `s2ism.dataio`
moved to `brighteyes.io`, as the section on MCS files lists, and `process` is
now `device`, as the section on the device explains.

### PSF simulation and estimation

The PSF simulation of BrightEyes-ISM and the PSF estimation of s2ISM now share
one package, `brighteyes.imaging.psf`, so import every name below from it:

| Original | New |
| --- | --- |
| `PSF_sim.GridParameters` | `GridParameters`, with the fields listed below |
| `PSF_sim.simSettings` | `SimulationSettings`, with the fields listed below |
| `PSF_sim.singlePSF` | `simulate_psf` |
| `PSF_sim.SPAD_PSF_3D`, `PSF_sim.SPAD_PSF_2D` | `simulate_spad_psf`, see below |
| `detector.circle`, `detector.square`, `detector.hexagon` | `pinhole_mask`, see below |
| `detector.det_coords` | `detector_coordinates` |
| `detector.custom_detector` | `detector_mask` |
| `detector.hex_to_airy`, `detector.airy_to_hex` | `convert_channel_layout`, see below |
| `mag_finder.scalar_psf` | `simulate_scalar_psf` |
| `mag_finder.scalar_psf_det` | `simulate_scalar_detection_psf` |
| `mag_finder.rect` | `rectangle_function` |
| `mag_finder.shift_value` | `theoretical_shift` |
| `mag_finder.loss_shift` | `magnification_loss` |
| `mag_finder.find_mag`, `mag_finder.loss_minimizer` | `estimate_magnification` |
| `misalignment.find_misalignment` | `estimate_misalignment` |
| `misalignment.realign_psf` | `center_psf` |
| `psf_estimator.GridFinder` | `estimate_grid`, see below |
| `psf_estimator.psf_width` | `estimate_psf_width` |
| `psf_estimator.psf_estimator_from_data` | `estimate_psf_from_data` |
| `psf_estimator.find_upsampling` | `choose_upsampling` |
| `psf_estimator.find_out_of_focus`, `psf_estimator.find_out_of_focus_from_param` | `find_out_of_focus_plane`, see below |
| `psf_estimator.find_max_discrepancy` | `find_max_discrepancy_plane` |
| `psf_estimator.conditioning` | `compare_psf_planes` |
| `psf_estimator.combine_psf_irf` | `combine_psf_irf` |
| `shift_vectors_minimizer.shift_matrix` | `detector_shift_vectors` |
| `shift_vectors_minimizer.rotation_matrix` | `rotation_matrix` |
| `shift_vectors_minimizer.mirror_matrix` | `mirror_matrix` |
| `shift_vectors_minimizer.crop_shift` | `select_central_shifts` |
| `shift_vectors_minimizer.transform_shift_vectors` | `transform_shift_vectors` |
| `shift_vectors_minimizer.loss_shifts` | `shift_vector_loss` |
| `shift_vectors_minimizer.loss_minimizer` | `fit_shift_vectors` |
| `shift_vectors_minimizer.find_parameters` | `estimate_detector_geometry` |
| `shift_vectors_minimizer.calc_shift_vectors` | `shift_vectors_from_parameters` |

`rect_grid`, `hex_grid`, `pinhole_array` and `transform_detector` are no
longer public, because they are steps of `detector_mask`, and
`GridParametersLike` is gone. The Gaussian helpers of `misalignment` moved to
`brighteyes.common`, as the section on shared helpers lists.

Several of these functions merged with another that did the same job, or
changed how they are called:

- `simulate_spad_psf` takes the arguments of `SPAD_PSF_3D` in the same order
  and returns the z-stack, unless you pass `plane`: then it simulates that one
  plane and returns the 2D arrays, each normalised to a sum of 1, as
  `SPAD_PSF_2D` did with `z_shift`. Because `SPAD_PSF_2D` took
  `n_photon_excitation`, `stedPar`, `z_shift` and `spad` in that order after
  the settings, pass them by keyword when you replace a positional call of it:
  `SPAD_PSF_2D(grid, ex, em, 2)` becomes
  `simulate_spad_psf(grid, ex, em, n_photon_excitation=2, plane=0)`. With STED
  settings it now runs: the original set the mask of your settings to a name
  the pupil rejected and failed. It simulates the donut from a copy of the
  settings, so yours keep their mask.
- `pinhole_mask(size, radius, shape)` takes the shape as `"square"`,
  `"circle"` or `"hexagon"` and raises `ValueError` for any other. A square
  takes half its side as `radius`, where `square` took the whole side.
- `convert_channel_layout(data, to)` reorders the last axis to the Airyscan
  channels with `to="airyscan"`, as `hex_to_airy` did, or to the hexagonal
  grid with `to="hexagonal"`, as `airy_to_hex` did.
- `estimate_magnification` takes the arguments of `loss_minimizer` in the same
  order, with `m_0=500`, `tol=1e-6` and `opt=None`, which means at most 10000
  iterations, as defaults, so a call of `find_mag` works unchanged.
- `find_out_of_focus_plane` compares the stacks you pass as `input_psf` on the
  planes of `grid`, as `find_out_of_focus` did, and otherwise simulates them,
  as `find_out_of_focus_from_param` did, with that function's arguments. It no
  longer takes `graph` and returns the discrepancy curve as a third value, as
  the section on figures explains.
- `detector_coordinates` raises `ValueError` for a geometry other than
  `"rect"` or `"hex"`, where `det_coords` raised a bare `Exception`.

```python
# Before
psf_2d, detection, excitation = sim.SPAD_PSF_2D(grid, ex, em, z_shift=100)
mask = detector.square(31, 6)
depth, psf = est.find_out_of_focus(grid, stack, mode="KL")

# After
psf_2d, detection, excitation = simulate_spad_psf(grid, ex, em, plane=100)
mask = pinhole_mask(31, 3, "square")
depth, psf, curve = find_out_of_focus_plane(grid=grid, input_psf=stack, mode="KL")
```

`GridFinder` became `estimate_grid`, a function that returns a frozen
`GridEstimate`, so the order of the calls can no longer be wrong. Its `grid`
is a copy of the grid you pass with the rotation, the mirroring and the
magnification that fit the data, and its `shift` is the shift between
neighbouring channels. The grid you pass is left unchanged, where
`GridFinder.estimate` changed the finder itself:

```python
# Before
finder = est.GridFinder(grid)
finder.estimate(data, ex.wl, em.wl, em.na)

# After
estimated = estimate_grid(data, grid, ex.wavelength, em.wavelength, em.na).grid
```

### Settings with spelled-out fields

`GridParameters` and `SimulationSettings`, and `TubulinSettings` of the image
simulation, are now dataclasses. Each takes its fields by keyword, with the
defaults they had, and the fields spell out what they hold, so code that sets
them one by one, as the examples do, changes the name it sets. The values
derived from the fields, such as `field_of_view` or `airy_unit`, are still
computed each time you read them, so they follow a field you change.

| Class | Before | After |
| --- | --- | --- |
| `GridParameters` | `pxsizex` | `pixel_size` |
| `GridParameters` | `pxsizez` | `plane_spacing` |
| `GridParameters` | `Nx` | `pixel_count` |
| `GridParameters` | `Nz` | `plane_count` |
| `GridParameters` | `pxpitch` | `detector_pitch` |
| `GridParameters` | `pxdim` | `detector_pixel_size` |
| `GridParameters` | `N` | `detector_size` |
| `GridParameters` | `M` | `magnification` |
| `GridParameters` | `rangex` | `field_of_view` |
| `GridParameters` | `rangez` | `axial_range` |
| `GridParameters` | `Nch` | `channel_count` |
| `SimulationSettings` | `n` | `refractive_index` |
| `SimulationSettings` | `wl` | `wavelength` |
| `SimulationSettings` | `h` | `aperture_radius` |
| `SimulationSettings` | `w0` | `beam_radius` |
| `SimulationSettings` | `gamma` | `polarization_amplitude` |
| `SimulationSettings` | `beta` | `polarization_phase` |
| `SimulationSettings` | `I0` | `intensity` |
| `SimulationSettings` | `mask_sampl` | `mask_sampling` |
| `SimulationSettings` | `sted_sat` | `sted_saturation` |
| `SimulationSettings` | `sted_pulse` | `sted_pulse_width` |
| `SimulationSettings` | `sted_tau` | `sted_lifetime` |
| `SimulationSettings` | `abe_index` | `aberration_indices` |
| `SimulationSettings` | `abe_ampli` | `aberration_amplitudes` |
| `SimulationSettings` | `f` | `focal_length` |
| `SimulationSettings` | `alpha` | `aperture_angle` |
| `TubulinSettings` | `xy_pixel_size` | `pixel_size` |
| `TubulinSettings` | `xy_dimension` | `image_size` |
| `TubulinSettings` | `xz_dimension` | `plane_count` |
| `TubulinSettings` | `z_pixel` | `plane_spacing` |
| `TubulinSettings` | `n_filament` | `filament_count` |
| `TubulinSettings` | `radius_filament` | `filament_radius` |
| `TubulinSettings` | `intensity_filament` | `filament_intensity_range` |

The other fields, such as `na`, `geometry`, `rotation`, `mirroring`,
`pinhole_shape`, `mask` and `field`, kept their names. Printing a grid or a
settings object replaces its `Print` method, and lists one field per line,
under the new names.

```python
# Before
grid = sim.GridParameters()
grid.pxsizex = 40
grid.Nx = 101
excitation = sim.simSettings(wl=640)
grid.Print()

# After
grid = GridParameters(pixel_size=40, pixel_count=101)
excitation = SimulationSettings(wavelength=640)
print(grid)
```

### Image simulation in `brighteyes.imaging.simulator`

The tubulin phantoms follow the same style, and `ImageSimulator` became a
function:

| Original | New |
| --- | --- |
| `Tubulin_sim.tubSettings` | `TubulinSettings`, with the fields listed above |
| `Tubulin_sim.functionPhTub` | `tubulin_phantom` |
| `Tubulin_sim.getElipsoid` | `ellipsoid` |
| `Tubulin_sim.thetaVariation` | `theta_variation` |
| `simulator.ImageSimulator` | `simulate_image` |

`simulate_image` returns a frozen `SimulatedImage` with the `ground_truth`,
the `clean` image and the `noisy` one, which `ImageSimulator` kept as
`ground_truth`, `clean_image` and `image`. Its steps, the methods `blur` and
`poisson_noise`, are no longer public, and the record has no `copy` method,
because nothing can change it. It draws the noise with the same call, so a
seeded run gives the same image:

```python
# Before
simulator = ImageSimulator(phantom, psf, signal=50)
simulator.forward()
noisy = simulator.image

# After
noisy = simulate_image(phantom, psf, signal=50).noisy
```

### BIRFI in `brighteyes.imaging.birfi`

`Birfi` became `birfi`, a function that runs the steps of `Birfi.run` in the
same order and returns a frozen `BirfiResult`. Its fields hold what the
methods kept: `t0` and `t1`, the fit `parameters`, the fitted curves as
`fit`, the `kernel` and the `irf`, and also the `forward_model` that
`plot_birfi_forward_model` draws. The steps, `find_t0_t1`, `fit_exponential`,
`generate_data_fit`, `generate_kernel` and `richardson_lucy_deconvolution`,
are no longer public. `birfi` takes `dt` without a default, and the arguments
of `run` beside it, and the figures take its result:

```python
# Before
estimator = Birfi(data, dt=0.1)
irf = estimator.run(steps=2000, rl_iterations=100)
estimator.plot_raw_and_fit()

# After
result = birfi(data, 0.1, steps=2000, rl_iterations=100)
irf = result.irf
plot_birfi_fit(result)
```

### FLISM in `brighteyes.imaging.flism`

The modules of FLISM are private now, so import its names from
`brighteyes.imaging.flism`. Its phasor functions moved to `brighteyes.common`
and its figures to `brighteyes.plotting`, as those sections list, and the
names that stay in FLISM changed like this:

| Original | New |
| --- | --- |
| `flism_data.FlimData` | `load_flim_data`, which returns a `FlimData` record, see below |
| `tools_phasor.estimate_irf`, `tools_phasor.richardson_lucy_deconvolution` | `estimate_irf`, see below |
| `tools_phasor.calculate_phasor_on_img_ch` | `write_channel_phasors` |
| `tools_phasor.calculate_phasor_on_img_pixels`, `tools_phasor.phasor_h5` | `write_pixel_phasors`, see below |
| `tools_phasor.find_shifts_irf_data` | `find_irf_shifts` |
| `tools_phasor.find_temporal_shifts` | `find_temporal_shifts` |
| `tools_phasor.align_image`, `tools_phasor.align_decays` | `align_image`, see below |
| `tools_phasor.calibrate_phasor` | `calibrate_phasor` |

Three of these merged with a function that does the same job:

- `align_decays(data, shifts)` is gone, because
  `align_image(data.sum((0, 1)), shifts)` gives the same array.
- `phasor_h5` became `write_pixel_phasors`, which writes the same file,
  `<name>_phasors_matrix.h5`, and takes a (y, x, time) stack as well as a
  (y, x, time, channel) one. It returns nothing, where `phasor_h5` returned a
  dataset of the file it had already closed. It takes the threshold as
  `threshold`, where `phasor_h5` used its `harmonic` as the threshold.
- `richardson_lucy_deconvolution` became `estimate_irf`, which takes the same
  arguments in the same order but names `tau_R` as `tau` and `T` as `period`,
  so a call that passed them by keyword uses the new names. It also runs 300
  iterations by default, `brighteyes.common.DEFAULT_IRF_ITERATIONS`, where
  `richardson_lucy_deconvolution` ran 30, so pass `iterations=30` to keep its
  result.

```python
# Before
irf = richardson_lucy_deconvolution(reference, t, 1.0, 2.5, period)

# After
irf = estimate_irf(reference, t, 1.0, 2.5, period, iterations=30)
```

`find_irf_shifts`, `find_temporal_shifts` and `calibrate_phasor` work again.
Under NumPy 2 the originals raised `ValueError: setting an array element with
a sequence`, and the functions now give the shifts they gave under NumPy 1.

`FlimData` is now a frozen record of what loading produced, and
`load_flim_data` reads it. It takes the arguments of the constructor of
`FlimData`, apart from `data_path_irf`, which is now `reference_path`, and
returns the summed histograms, the laser histograms and the metadata of the
sample and of the reference. It closes the files, where `FlimData` kept them
open in `data` and `data_irf`. The phasor methods became functions that take
the record, and each method named after the reference became a `reference`
flag:

| Before | After |
| --- | --- |
| `FlimData(data_path, data_path_irf)`, `data.load_data(path)`, `data.load_data_irf(path)` | `load_flim_data(data_path, reference_path)` |
| `data.calculate_phasor_global()`, `data.calculate_phasor_global_irf()` | `global_phasor(flim)`, `global_phasor(flim, reference=True)` |
| `data.calculate_phasor_laser()`, `data.calculate_phasor_laser_irf()` | `laser_phasor(flim)`, `laser_phasor(flim, reference=True)` |
| `data.calculate_correction_coeff()` | `correction_coefficient(flim)` |
| `data.phasor_global_corrected()`, `data.phasor_global_corrected_irf()` | `corrected_global_phasor(flim)`, `corrected_global_phasor(flim, reference=True)` |

The record holds only what loading produced, so several attributes of
`FlimData` are gone. The phasors it kept, `phasors_global`,
`phasors_global_irf`, `phasor_laser` and `phasor_laser_irf`, come from
`global_phasor` and `laser_phasor`, and `bin_number` and `channel_number` are
the two sizes of `flim.data_hist.shape`. `correction_coefficient` returns the
coefficient without storing it, so `correction_coeff` keeps the value passed
to `load_flim_data`. Besides the open files `data` and `data_irf`, the record
drops `sliced_data`, `data_laser_hist_non_sliced`, `calib_ref`, `phasors` and
`shift_term`, which nothing filled in.

As before, `corrected_global_phasor(flim, reference=True)` turns the phasors
of the reference by the phase of the sample's laser phasor:

```python
# Before
data = FlimData(data_path, data_path_irf=reference_path)
corrected = data.phasor_global_corrected_irf()

# After
flim = load_flim_data(data_path, reference_path=reference_path)
corrected = corrected_global_phasor(flim, reference=True)
```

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
| `birfi.utils.partial_convolution`, `brighteyes_ism.simulation.utils.partial_convolution` | `partial_convolution` |
| `s2ism.s2ism.partial_convolution_rfft` | `partial_convolution_rfft` |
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
| `Alignment.sum_channel_applying_shifts` | `sum_shifted_channels` |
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
`calculate_phasor`, `calculate_irf_correction`, `phasor_delay` and the phasor
methods of FLISM's `FlimData`, now `global_phasor` and `laser_phasor`, can
change in the last bit. Four other changes follow from the merge:

- `phasor` takes the time axis last by default, where `calculate_phasor` took
  a 2D stack as (time, channel). Pass `time_axis=0` for such a stack.
  `calculate_phasor` also defaulted to `threshold=1`, and `phasor` to
  `threshold=0`. Photon counts give the same result with either default,
  because a count below 1 is 0. A histogram normalised to a sum below 1 gave
  NaN with the old default and gives its phasor now; pass `threshold=1` to
  keep the NaN.
- One histogram gives a 0-d array, where `calculate_phasor` returned a complex
  scalar. `phasor_delay` returns its phasor as a 0-d array too, and so does
  `laser_phasor`, so a check such as `isinstance(value, complex)` is now false
  for them.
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

`phasor_map` returns the complex phasor of each pixel, so its result has the
shape of the stack without the time axis. `calculate_phasor_on_img` stored
each phasor in a real array shaped like the stack, which kept the real part,
repeated along the time axis, and lost the imaginary part. `phasor_map` also
takes a (y, x, time) stack, which `calculate_phasor_on_img` refused.

The packages `brighteyes_flism` and `brighteyes_mcs_dataprep` also exported
some of these names at their top level, such as `centroid`, `linear_shift`,
`calculate_tau_phi` and `normalize_histogram`. Those names come from
`brighteyes.common` as well.

## Read and write MCS files with `brighteyes.io`

Every function that reads a BrightEyes MCS file or writes analysis results
into one now comes from `brighteyes.io`. The package holds the current and the
legacy reader of BrightEyes-MCS-Reader, the output writers, the file
fingerprints and the output builder of BrightEyes-MCS-DataPrep, the two
calibration loaders of FLISM and the file helpers of s2ISM, so import them from
it, for example `from brighteyes.io import read_signal`. The modules
`brighteyes.mcs.reader` and `brighteyes.imaging.io` are gone.

Most functions and classes kept their names in the move: `Signal`,
`DatasetInfo`, `list_datasets`, `read_signal`, `load_raw`,
`load_virtual_channel`, `MCSMetadata`, `ensure_output_group`,
`channel_fingerprint`, `load_calibration_summary` and
`load_calibration_fit_traces`. The others were renamed, and the copies that
did the same job under two names became one:

| Original | New |
| --- | --- |
| `brighteyes_mcs_reader.reader.is_brighteyes_mcs_h5`, `brighteyes_mcs_reader.reader.is_brightemcs_h5`, `s2ism.dataio.is_mcs_file` | `is_mcs_file` |
| `brighteyes_mcs_reader.reader.load_default_output_spad` | `load_default_output` |
| `brighteyes_mcs_reader.reader.load_default_irf` | `load_default_trace(source, "irf")` |
| `brighteyes_mcs_reader.reader.load_default_ref` | `load_default_trace(source, "reference")` |
| `brighteyes_mcs_reader.reader_legacy.load`, `s2ism.dataio.load_mcs`, `brighteyes_ism.dataio.mcs.load` | `load_legacy` |
| `brighteyes_mcs_reader.reader_legacy.metadata_load` | `load_legacy_metadata` |
| `brighteyes_mcs_reader.reader_legacy.metadata_print` | `print(load_legacy_metadata(path))` |
| `brighteyes_mcs_reader.reader_legacy.metadata(h5_file)`, `brighteyes_mcs_reader.reader_legacy.MCSMetadata(h5_file)` | `load_legacy_metadata(path)` |
| `s2ism.dataio.list_mcs_datasets` | `list_datasets` |
| `s2ism.dataio.read_mcs_signal` | `read_signal` |
| `brighteyes_mcs_dataprep.h5_output_writers.H5OutputProduct` | `OutputProduct` |
| `brighteyes_mcs_dataprep.h5_output_writers.write_attrs` | `write_attributes` |
| `brighteyes_mcs_dataprep.h5_output_writers.resolve_output_run_id` | `resolve_run_id` |
| `brighteyes_mcs_dataprep.h5_output_writers.write_h5_output_run` | `write_output_run` |
| `brighteyes_mcs_dataprep.h5_file_hash.channel_fingerprint_file_hash` | `fingerprint_hash` |
| `brighteyes_mcs_dataprep.h5_file_hash.channel_fingerprint_file_hash_attrs` | `fingerprint_hash_attributes` |
| `brighteyes_mcs_dataprep.h5_data_calibrator.H5OutputBuilder` | `OutputBuilder` |
| `brighteyes_mcs_dataprep.h5_data_calibrator.build_h5_output`, `brighteyes_mcs_dataprep.h5_data_calibrator.add_output_to_h5_file` | `build_output` |
| `brighteyes_mcs_dataprep.h5_data_calibrator.show_h5_structure` | `show_structure` |
| `brighteyes_mcs_dataprep.h5_data_calibrator.show_h5_structure_html` | `show_structure_html` |

`load_default_trace` reads the summed IRF and the summed reference trace with
the same checks the two loaders made, and raises `ValueError` for any other
`kind`.

`brighteyes_flism` also exported several of these names at its top level, such
as `load_raw` and `write_h5_output_run`. `brighteyes.imaging.flism` no longer
does, so import them from `brighteyes.io` under their new names.

`MCSMetadata` is now a dataclass whose fields hold what the file records,
under the names they had before. You get one from `load_legacy_metadata` or
`load_legacy`, because the class no longer reads an open file itself: it takes
its fields by keyword only, so `MCSMetadata(h5_file)` raises `TypeError`. The
properties it derives from the fields take spelled-out names, and printing the
object replaces its `Print` method, with the same table as output:

| Before | After |
| --- | --- |
| `pxdwelltime` | `pixel_dwell_time` |
| `frametime` | `frame_time` |
| `framerate` | `frame_rate` |
| `pxsizes`, `pxszizes` | `pixel_sizes` |
| `nmicroim` | `microimage_count` |
| `ndatapoints` | `word_count` |
| `dfd_freq` | `dfd_frequency` |
| `dfd_nbins` | `dfd_bin_count` |
| `metadata.Print()` | `print(metadata)` |

```python
# Before
from brighteyes_mcs_reader import reader_legacy

data, meta = reader_legacy.load(path)
meta.Print()
dwell_time = meta.pxdwelltime

# After
from brighteyes.io import load_legacy

data, meta = load_legacy(path)
print(meta)
dwell_time = meta.pixel_dwell_time
```

`OutputBuilder` no longer takes the keywords and properties that
BrightEyes-MCS-DataPrep had already deprecated with a warning. Pass the names
they stood for instead: `create_sum_channels` for `create_sum`,
`create_sum_channels_with_skew_correction` for `create_sum_using_shift` and
`create_sum_shifted`, `sum_channels_run_id` for `sum_run_id`, and
`sum_channels_with_skew_correction_run_id` for `sum_using_shift_run_id`.

## Calibrate with `brighteyes.calibration`

The calibration of BrightEyes-MCS-DataPrep, which fits the decay of each
channel against an IRF and aligns the channels in time, now comes from
`brighteyes.calibration`, and `brighteyes.mcs` is gone. Its `Alignment` class
held only static methods, so each method became a function. Those that only
calibration uses are in `brighteyes.calibration`, and those that FLISM and
BIRFI use too are in `brighteyes.common`, as the section on shared helpers
lists. Import every name in the table from `brighteyes.calibration`, for example
`from brighteyes.calibration import calibrate_file`:

| Original | New |
| --- | --- |
| `brighteyes_mcs_dataprep.h5_data_calibrator.H5DataCalibrator` | `Calibrator` |
| `brighteyes_mcs_dataprep.h5_data_calibrator.calibrate_h5_file` | `calibrate_file` |
| `Alignment.clean_irf`, `Alignment.clean_irf_stack` | `clean_irf` |
| `Alignment.IRF_from_data_deconvolution` | `estimate_irf_from_reference` |
| `Alignment.fit_data_with_ref_or_irf` | `fit_decay` |
| `Alignment.perform_fit_data` | `fit_decay_to_irf` |
| `Alignment.fit_model_data` | `irf_convolved_decay` |
| `Alignment.estimate_peak_dT_bins` | `estimate_peak_shift` |
| `Alignment.generate_fit_maps` | `fit_lifetime_maps` |

`estimate_channel_skew` kept its name. The four figures of
`brighteyes_mcs_dataprep.graph` kept theirs too, but moved to
`brighteyes.plotting`, as the section on figures below says.

`clean_irf` takes the arguments of `clean_irf_stack`, `time_axis` and
`normalize` included, so it cleans one trace or a stack of any shape. A
single trace gives the same array as the old `clean_irf`. Because it converts
its input with `brighteyes.common.as_numpy`, it also takes a torch tensor on
the GPU, which made `clean_irf_stack` fail.

Three arguments that were ignored are gone, so drop them from your calls:
`show_progress` of `fit_lifetime_maps` and of
`brighteyes.common.sum_shifted_channels`, and `shifted_sum_show_progress` of
`brighteyes.io.OutputBuilder`.

`fit_lifetime_maps` fits the built-in model to 8192 pixels at a time, or
65536 on a CUDA device, with
`brighteyes.common.fit_batched`, on the device its new `device` argument
names, so it no longer takes `n_jobs`, `backend` and `job_chunk_size`, which
spread the pixels over joblib workers. Drop them from your calls. A custom
`model_fn` is still fitted one pixel at a time with SciPy, and so is a pixel
whose batched fit does not converge. The batched fit stops at a tighter
tolerance than SciPy, so its maps can differ slightly from the old ones. It
also fits each pixel from its starting `dT` and from one bin to either side,
and keeps the fit of lowest cost, so a pixel whose cost has more than one
minimum can end in a different one. The cost has a corner every bin along
`dT`: at every whole bin in `irf_shift` mode, where the IRF is shifted by
linear interpolation, and in `model_shift` mode wherever the start of a bin of
the shifted decay crosses the start of the period. A fit that stops on a
corner where the cost rises to both sides now gives that `dT` exactly, where
the old function stopped just beside it, and a fit that stops on a corner
where the cost keeps falling to one side is fitted again with SciPy. An
unknown `mode` or `fit_type`, a `t` of fewer than two samples, or an unevenly
spaced `t` now raises `ValueError` for the built-in model, where the old
function returned maps of NaN unless `catch_exceptions` was `False`.

```python
# Before
from brighteyes_mcs_dataprep import Alignment, calibrate_h5_file

calibrate_h5_file(data_path, reference_path)
cleaned = Alignment.clean_irf_stack(irf_stack, normalize=True)
maps = Alignment.generate_fit_maps(data, irf, t, period, show_progress=False, n_jobs=-1)

# After
from brighteyes.calibration import calibrate_file, clean_irf, fit_lifetime_maps

calibrate_file(data_path, reference_path)
cleaned = clean_irf(irf_stack, normalize=True)
maps = fit_lifetime_maps(data, irf, t, period)
```

`brighteyes_flism` also exported `Alignment`, `H5DataCalibrator`,
`calibrate_h5_file`, `generate_fit_maps` and the other fitting functions at
its top level. `brighteyes.imaging.flism` no longer does, so import them from
`brighteyes.calibration` under their new names.

## Draw figures with `brighteyes.plotting`

Every function that draws a figure now comes from `brighteyes.plotting`, so
the code that computes never imports matplotlib, and only this package needs
the `plot` extra. It holds the figures of `brighteyes_ism.analysis.Graph_lib`,
of FLISM and of `brighteyes_mcs_dataprep.graph`, the FRC plot, the region
selector of focusISM and the plot methods of BIRFI, so import them from it, for
example
`from brighteyes.plotting import show_image`. The module
`brighteyes.imaging.plotting` is gone, and `brighteyes.imaging.flism` and
`brighteyes.calibration` no longer export figures.

Most figures kept their names: `ColorMap2D`, `show_flim`, `bluehot`,
`greenhot`, FLISM's `plot_phasor`, `plot_tau`, `plot_universal_circle`,
`plot_flim_image`, `show_flim_equalized`, `build_lifetime_equalizer`,
`apply_lifetime_equalizer`, `plot_lifetime_summary`,
`plot_equalized_lifetime_summary` and `plot_channel_skew_correction`, and the
calibration figures `plot_lifetime_histogram`,
`plot_calibration_lifetime_summary`, `plot_calibration_shift_summary` and
`plot_calibration_fit_traces`. The others were renamed:

| Original | New |
| --- | --- |
| `Graph_lib.ShowImg` | `show_image` |
| `Graph_lib.ShowStack` | `show_stack` |
| `Graph_lib.StackSlider` | `add_stack_sliders` |
| `Graph_lib.ShowDataset` | `show_dataset` |
| `Graph_lib.PlotShiftVectors` | `plot_shift_vectors` |
| `Graph_lib.ShowFingerprint` | `show_fingerprint` |
| `Graph_lib.depth_stack` | `show_depth_stack` |
| `FRC_lib.plotFRC` | `plot_frc` |
| `FocusISM_lib.Selector` | `RegionSelector`, whose `line_select_callback` is now `on_select` |
| `birfi.utils.plot_dataset` | `plot_channels` |
| `Birfi.plot_raw_and_fit()` | `plot_birfi_fit(result)`, with the `BirfiResult` of `birfi` |
| `Birfi.plot_forward_model()` | `plot_birfi_forward_model(result)`, with the `BirfiResult` of `birfi` |
| `brighteyes_flism.tools_phasor.cmap2d` | `lifetime_colors` |
| `brighteyes_flism.tools_phasor.equalized_lifetime_tick_values` | `equalized_lifetime_ticks` |
| `brighteyes_flism.tools_phasor.plot_funny_single_phasor` | `plot_single_phasor` |
| `brighteyes_flism.tools_phasor.show_lifetime_histogram` | `plot_lifetime_histogram`, see below |

FLISM and BrightEyes-MCS-DataPrep each carried a copy of the two calibration
summaries, and brighteyes keeps the one of BrightEyes-MCS-DataPrep. Its
`plot_calibration_shift_summary` draws the delay correction and the fitted
delay of each channel. A summary table from an older calibration has no
`fitted_delay_ns` and `fitted_delay_err_ns` columns, so for such a table the
figure draws the delay correction alone, with `delay_correction_err_ns` as its
error bars, as FLISM's copy did. Both summaries also read the older column
names `index`, `channel_skew_bins` and `channel_skew_err_bins`.

`ColorMap2D` is now a dataclass, and its constructor takes the fields, whose
names are spelled out: `var_bounds` became `value_range` and `int_bounds`
became `intensity_range`.

```python
# Before
color_map = ColorMap2D()
color_map.var_bounds = [1, 4]
color_map.int_bounds = [0, 100]

# After
color_map = ColorMap2D(value_range=[1, 4], intensity_range=[0, 100])
```

When `ColorMap2D` equalizes the luminance of its colors, a black entry of the
color map, such as the last one of `Greys` or the first one of `bone`, now
stays black, where it turned into NaN.

`plot_single_phasor` draws on new axes when you pass none. Its original,
`plot_funny_single_phasor`, failed without axes and also with them, because it
set the axis limits through methods that matplotlib axes do not have.

FLISM's `show_lifetime_histogram` computed the lifetimes of a phasor map and
drew their histogram in one call. Compute the lifetimes with
`brighteyes.common.tau_phi` or `brighteyes.common.tau_m` instead, and pass
them to `plot_lifetime_histogram`, which draws the histogram as a filled
outline rather than as bars:

```python
# Before
show_lifetime_histogram(phasors, method="tau_phi", interval=(-2, 6), bin_number=50)

# After
lifetime = 1e9 * tau_phi(phasors.real, phasors.imag, dfd_freq=40e6)
plot_lifetime_histogram(lifetime, lifetime_bounds=(-2, 6), bins=50, gaussian=False)
```

Two computations no longer draw while they run. `focus_ism` no longer opens
a window to select its calibration region, as the section on ISM shows, and
the out-of-focus search of s2ISM no longer draws its curve when `graph` is
true.
`find_out_of_focus_plane`, which replaces `find_out_of_focus` and
`find_out_of_focus_from_param`, takes no `graph` and returns the curve as a
third value: the KL divergence or the Pearson correlation of each plane of the
PSF with its first plane. `find_max_discrepancy_plane`, formerly
`find_max_discrepancy`, no longer takes `graph` either.
`plot_out_of_focus_curve` draws the figure that `graph` gave from the curve,
the spacing of the planes and the depth found:

```python
# Before
depth, psf = est.find_out_of_focus(grid, stack, mode="Pearson", graph=True)

# After
depth, psf, curve = find_out_of_focus_plane(grid=grid, input_psf=stack)
plot_out_of_focus_curve(curve, grid.plane_spacing, depth)
```

Without a grid, `find_out_of_focus_plane` spaces its planes by
`round(1.5 * exPar.depth_of_field / 60)`, which is the spacing to pass.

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
| `reconstruct_max_likelihood`, `reconstruct_in_batches` | `process="gpu"`, which fell back to the CPU without CUDA, and any other string ran on the CPU | `device="auto"` |
| `simulate_spad_psf`, formerly `SPAD_PSF_3D` and `SPAD_PSF_2D` | `process="gpu"`, read the same way | `device="auto"` |
| `birfi`, formerly `Birfi` | `device=None`, or any device name torch accepts, such as `"mps"` | `device="auto"`, or a `torch.device` for a device other than the CPU and CUDA |
| `sum_shifted_channels`, formerly `Alignment.sum_channel_applying_shifts` | `backend="auto"`, which warned when it fell back to the CPU, ignored case and surrounding spaces, and took `"numpy"` and `"np"` as names of the CPU | `device="auto"` |

A call that passed `process="gpu"` to keep the reconstruction on the GPU when
one is present passes `device="auto"`, because `device="gpu"` now stops on a
machine without CUDA. A call that passed `backend="numpy"` or `backend="np"`
passes `device="cpu"`, and so does an `OutputBuilder` given
`shifted_sum_backend="numpy"`. The builder checks `shifted_sum_backend` when
it is created, so a name such as `"numpy"` or `"GPU"` raises `ValueError`, and
`"gpu"` on a machine without CUDA raises `RuntimeError`, before `build` changes
any file:

```python
# Before
s2.max_likelihood_reconstruction(dset, psf, process="cpu")
Alignment.sum_channel_applying_shifts(data, shifts, backend="numpy")

# After
s2.reconstruct_max_likelihood(dset, psf, device="cpu")
sum_shifted_channels(data, shifts, device="cpu")
```

s2ISM still moves a reconstruction to the CPU when the GPU runs out of
memory, as before.

## Removed functions

These functions had no callers in the packages, their examples or their
documentation, and were removed. Code that needs one of them has to keep its
own copy. No other function or class was removed from the package versions
brighteyes was built from, although some became private or merged into another,
as the sections above say. Functions the original packages added later are not
included.

- From `Deconv_lib`: `FRC_MultiImg_RL_FFT`, `FRC_MultiImg_RL_FFT_2`,
  `MultiImg_RL_FFT_2`, `PSF_FRC`, `convolution_matrix`, `deconv_RL_FFT`,
  `deconv_Wiener`, `deconv_Wiener_FFT`, `disk2d` and `gauss2d`.
  `MultiImg_RL_FFT` became `richardson_lucy_multi_image`, and `PadDataset`
  and `UnpadDataset` moved to `brighteyes.common`.
- From `Tools_lib`: `ArgMaxND`, `FWHM`, `RadialSpectrum`, `check_saturation`,
  `fit_to_gaussian`, `low_pass`, `normalized_absolute_difference` and
  `point_cloud_from_img`.
