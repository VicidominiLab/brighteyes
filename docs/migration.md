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
prefix changes and every module keeps its name: `birfi` becomes
`brighteyes.imaging.birfi`, `brighteyes_flism` becomes
`brighteyes.imaging.flism`, `brighteyes_mcs_reader` becomes
`brighteyes.mcs.reader` and `brighteyes_mcs_dataprep` becomes
`brighteyes.mcs.dataprep`. For example, `from birfi.birfi import Birfi` becomes
`from brighteyes.imaging.birfi.birfi import Birfi`.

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
each in `brighteyes.common`, and every name below now comes from there, for
example `from brighteyes.common import partial_convolution`. A function
listed under a new name takes the same arguments as before unless the table
says otherwise.

| Original | New |
| --- | --- |
| `birfi.utils.partial_convolution` | `partial_convolution` |
| `brighteyes_flism.tools_phasor.partial_convolution_fft` | `partial_convolution` |
| `Alignment.partial_convolution_fft` | `partial_convolution` |

## Choose the device

Every function that runs on torch now takes a `device` argument, and
`brighteyes.common.select_device` reads it the same way everywhere. `"auto"`,
the default, runs on the first CUDA device when torch finds one and on the CPU
otherwise, without a warning. `"cpu"` runs on the CPU, and `"gpu"` or `"cuda"`
runs on the first CUDA device, so it raises `RuntimeError` on a machine without
CUDA. Any other string raises `ValueError`, and a `torch.device` is used as
given.

The arguments it replaces had several names, and each read its value its own way:

| Function | Before | After |
| --- | --- | --- |
| `max_likelihood_reconstruction`, `batch_reconstruction` | `process="gpu"`, which fell back to the CPU without CUDA, and any other string ran on the CPU | `device="auto"` |
| `SPAD_PSF_3D`, `SPAD_PSF_2D` | `process="gpu"`, read the same way | `device="auto"` |
| `Birfi` | `device=None` | `device="auto"` |
| `Alignment.sum_channel_applying_shifts` | `backend="auto"`, which warned when it fell back to the CPU, with `"numpy"` and `"np"` as names of the CPU | `device="auto"` |

A call that passed `process="gpu"` to keep the reconstruction on the GPU when
one is present passes `device="auto"`, because `device="gpu"` now stops on a
machine without CUDA. A call that passed `backend="numpy"` or `backend="np"`
passes `device="cpu"`, and so does an `H5OutputBuilder` given
`shifted_sum_backend="numpy"`, which now raises `ValueError` there:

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
  keeps `MultiImg_RL_FFT`, `PadDataset` and `UnpadDataset`.
- From `Tools_lib`: `ArgMaxND`, `FWHM`, `RadialSpectrum`, `check_saturation`,
  `fit_to_gaussian`, `low_pass`, `normalized_absolute_difference` and
  `point_cloud_from_img`.
