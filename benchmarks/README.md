# Benchmarks

The scripts in this folder time the slowest algorithms of BrightEyes on the
packaged example data, so that a faster implementation can show its gain over
the code it replaces. Each script builds its input from
`brighteyes.datasets.fetch` or from a seeded random generator, calls one public
function the way the example notebooks call it, and returns the seconds each
call took.

## Running the benchmarks

`run.py` runs every script in turn and writes their timings to one JSON file:

```
uv run python benchmarks/run.py --device cpu --repeat 3 --output timings.json
```

The device option reaches only the functions that take a device, which are
`fit_lifetime_maps`, `focus_ism`, `birfi`, `reconstruct_max_likelihood` and
`richardson_lucy_multi_image` today; the others run on the CPU either way.
With `--device gpu` those five run on the first CUDA device, and the run stops before the first timing when
torch finds no CUDA device.

`--repeat` sets how many timed calls each script makes. One untimed call comes
before them, because the first call also loads libraries and fills caches,
which no later call repeats. The JSON file records the device
the run used, the versions of torch and NumPy, and for each script the inputs
it built and the seconds of each timed call. `lifetime_fit_maps.py` fits the
same image twice, once with `fit_type="likelihood"` and once with
`fit_type="curve_fit"`, so its seconds are listed under the name of each fit
type.

A full run takes several minutes, so run it on a machine that has nothing else
to do, or in CI.

## Running them in CI

The Benchmarks workflow runs only when someone starts it: open the Actions
tab, choose Benchmarks, then Run workflow, and pick the branch to time. It
runs `run.py` on the CPU of a Windows runner with three repeats and uploads
`benchmark-results.json` as an artifact of the run. GitHub's runners differ
in speed from one run to the next, so compare two branches by runs made close
together, and repeat both runs before trusting a small difference.

## What each script times

| Script | Function | Input |
| --- | --- | --- |
| `lifetime_fit_maps.py` | `brighteyes.calibration.fit_lifetime_maps` | Poisson decays over the 32 by 32 image of `ism-cell-small`, repeated to 96 by 96 |
| `focus_ism.py` | `brighteyes.imaging.focus_ism.focus_ism` | `tomm20-deconv3-raw-small` |
| `flism_phasor_map.py` | `brighteyes.common.phasor_map` | Poisson decays over the image of `tomm20-deconv3-raw-small` |
| `frc.py` | `brighteyes.imaging.frc.resolution`, with LOWESS smoothing | the even and the odd frames of `tomm20-deconv3-raw-small` |
| `birfi.py` | `brighteyes.imaging.birfi.birfi` | `birfi-small` |
| `multi_image_deconvolution.py` | `brighteyes.imaging.deconvolution.richardson_lucy_multi_image` | `tomm20-deconv3-raw-small` and `tomm20-deconv3-psf-small` |
| `s2ism.py` | `brighteyes.imaging.s2ism.reconstruct_max_likelihood` | `tomm20-deconv3-raw-small` and `tomm20-deconv3-psf-small` |

A new script follows the same shape. It defines `INPUTS`, the names of what
it builds its input from, and a function `benchmark(device, repeat)` that
returns the timings of `time_call` from `_timing.py`, or a dictionary of them
by name when it times one function in more than one way. Adding the module to
`BENCHMARKS` in `run.py` includes it in every run.

Python runs `run.py` with this folder first on its import path, so `run.py`
can import each script by its file name. The same order makes `birfi.py` and
`s2ism.py` hide the original `birfi` and `s2ism` packages of the `reference`
dependency group while the benchmarks run. For mypy, which has this folder on
its search path as well, `import s2ism` names the script too. A new script
takes a name that no installed package uses.
