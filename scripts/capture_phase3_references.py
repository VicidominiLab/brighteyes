"""Capture results of the original packages for the regression tests to compare with.

The captures cover the lifetime fit maps, the phasor map and both phasor
writers, the shifted channel sums, FLISM's IRF estimate and the multi-image
deconvolution. The originals come from the `reference` dependency group, and
the inputs from the packaged crops and a seeded generator. Run the script from
the repository root with that group, naming the directory to write to:

    uv run --group reference python scripts/capture_phase3_references.py tests/data/phase3

Each file holds the inputs, the results and the name, version and git commit
of the package that computed them. A capture already in the directory is
kept, so only missing files are written.
"""

import argparse
import importlib
import json
import os
import tempfile
from collections.abc import Callable
from importlib.metadata import distribution
from pathlib import Path
from typing import Any, cast

import h5py
import numpy as np
import torch
from brighteyes_flism import tools_phasor
from brighteyes_ism.analysis import Deconv_lib
from brighteyes_mcs_dataprep import alignment
from threadpoolctl import threadpool_limits

from brighteyes.datasets import fetch

SEED = 20261130
PERIOD_NS = 25.0
BINS = 64
FIT_TYPES = ("likelihood", "curve_fit_circular", "curve_fit")
PHASOR_SETTINGS = ((1, 1), (0, 2))

Arrays = dict[str, np.ndarray]

# importing brighteyes_flism replaces generate_fit_maps on this class with a
# copy that fails with the pinned brighteyes-mcs-dataprep, so the class is
# loaded again to get its own method back
Alignment = importlib.reload(alignment).Alignment


def source(name: str) -> np.ndarray:
    """Name the installed distribution that produced a capture.

    A distribution installed from git is named with the commit it was built from.
    """
    installed = distribution(name)
    direct_url = json.loads(installed.read_text("direct_url.json") or "{}")
    commit = direct_url.get("vcs_info", {}).get("commit_id")
    suffix = f" commit {commit}" if commit else ""
    return np.array(f"{name} {installed.version}{suffix}")


def time_axis() -> np.ndarray:
    """Return the start of each time bin of one 25 ns laser period, in ns."""
    return np.arange(BINS) * PERIOD_NS / BINS


def convolved_decays(irf: np.ndarray, tau_ns: np.ndarray) -> np.ndarray:
    """Return unit-sum decays of lifetimes `tau_ns`, convolved periodically with `irf`."""
    decay = np.exp(-time_axis() / tau_ns[..., None])
    model = np.fft.irfft(np.fft.rfft(irf) * np.fft.rfft(decay), BINS)
    return cast("np.ndarray", model / model.sum(axis=-1, keepdims=True))


def capture_fit_maps() -> Arrays:
    """Fit the lifetime of each pixel of a 32 by 32 image with each fit type.

    The decays follow the intensity of the `ism-cell-small` crop, with
    lifetimes from 1.5 to 4 ns across the columns. Three pixels hold no
    counts, three hold NaN in every bin and one holds NaN in one bin.
    """
    t = time_axis()
    irf = np.exp(-0.5 * ((t - 2.0) / 0.3) ** 2)
    with np.load(fetch("ism-cell-small"), allow_pickle=False) as archive:
        image = archive["raw"].sum(axis=(0, 1, 4, 5)).astype(np.float64)
    tau_ns = np.broadcast_to(np.linspace(1.5, 4.0, image.shape[1]), image.shape)
    rate = image[..., None] * convolved_decays(irf, tau_ns)
    data = np.random.default_rng(SEED).poisson(rate).astype(np.float64)
    data[0, :3] = 0
    data[1, :3] = np.nan
    data[2, 0, 5] = np.nan
    arrays = {
        "source": source("brighteyes-mcs-dataprep"),
        "data": data,
        "irf": irf,
        "t": t,
        "period": np.array(PERIOD_NS),
    }
    for fit_type in FIT_TYPES:
        maps = Alignment.generate_fit_maps(
            data,
            irf,
            t,
            PERIOD_NS,
            initial_tau=4.0,
            initial_dT=1.0,
            initial_C=1.0,
            mode="irf_shift",
            fit_type=fit_type,
            force_C_normalized=True,
            show_progress=False,
        )
        for name, value in maps.items():
            if isinstance(value, np.ndarray):
                arrays[f"{fit_type}/{name}"] = value
    return arrays


def phasor_stack() -> np.ndarray:
    """Return an `(x, y, time, channel)` stack of decays of four detector channels.

    The decays follow the intensity of four central channels of the
    `ism-cell-small` crop. One pixel holds no counts and one holds NaN.
    """
    with np.load(fetch("ism-cell-small"), allow_pickle=False) as archive:
        channels = archive["raw"].sum(axis=(0, 1, 4))[..., 11:15].astype(np.float64)
    decay = np.exp(-np.arange(BINS) / 12.0)
    rate = 20.0 * channels[:, :, None, :] * (decay / decay.sum())[None, None, :, None]
    stack: np.ndarray = np.random.default_rng(SEED).poisson(rate).astype(np.float64)
    stack[0, 0] = 0
    stack[0, 1] = np.nan
    return stack


def capture_phasor_map() -> Arrays:
    """Compute the phasors of every pixel with FLISM's loops and writers.

    `calculate_phasor_on_img` gets the channel sum with a leading z axis; the
    writers get the four channels and write blocks of 10 by 10 pixels, so the
    last block of each axis is partial.
    """
    stack = phasor_stack()
    arrays = {"source": source("brighteyes-flism"), "stack": stack}
    working_directory = Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        try:
            for threshold, harmonic in PHASOR_SETTINGS:
                key = f"threshold_{threshold}_harmonic_{harmonic}"
                arrays[f"phasor_map/{key}"] = tools_phasor.calculate_phasor_on_img(
                    stack.sum(axis=-1)[None], threshold, harmonic
                )
                tools_phasor.calculate_phasor_on_img_ch(
                    stack, threshold, harmonic, phasor_data_size=10
                )
                with h5py.File("dataset_of_phasor_per_channel", "r") as handle:
                    arrays[f"channel_phasors/{key}"] = handle["h5_dataset_p"][()]
                tools_phasor.calculate_phasor_on_img_pixels(
                    "sample.h5", stack, threshold, harmonic, phasor_pix_data_size=10
                )
                with h5py.File("sample_phasors_matrix.h5", "r") as handle:
                    arrays[f"pixel_phasors/{key}"] = handle["h5_dataset_phasor_pix"][()]
        finally:
            os.chdir(working_directory)
    return arrays


def capture_shifted_channels() -> Arrays:
    """Sum the shifted channels of a 16 by 16 corner of the `ism-cell-small` crop.

    The first sum keeps every axis and reverses the shifts, as the lifetime
    notebooks call it; the second sums the image and keeps the shifts.
    """
    with np.load(fetch("ism-cell-small"), allow_pickle=False) as archive:
        data = archive["raw"][:, :, :16, :16]
    shifts = np.random.default_rng(SEED).uniform(-3.0, 3.0, data.shape[-1])
    return {
        "source": source("brighteyes-mcs-dataprep"),
        "data": data,
        "shifts": shifts,
        "every_axis": Alignment.sum_channel_applying_shifts(
            data, shifts, axis=(), backend="cpu", show_progress=False
        ),
        "summed_image": Alignment.sum_channel_applying_shifts(
            data, shifts, reverse_shifts=False, backend="cpu", show_progress=False
        ),
    }


def capture_flism_irf() -> Arrays:
    """Estimate the IRF of a reference decay of 2.5 ns, with FLISM's defaults and with 30 plain iterations."""
    t = time_axis()
    irf = np.exp(-0.5 * ((t - 3.0) / 0.25) ** 2)
    rate = 2e4 * convolved_decays(irf, np.array(2.5))
    reference = np.random.default_rng(SEED).poisson(rate).astype(np.float64)
    estimate = tools_phasor.estimate_irf
    return {
        "source": source("brighteyes-flism"),
        "reference": reference,
        "t": t,
        "default": estimate(torch.from_numpy(reference), t, 1.0, 2.5, PERIOD_NS)
        .numpy()
        .copy(),
        "plain": estimate(
            torch.from_numpy(reference),
            t,
            1.0,
            2.5,
            PERIOD_NS,
            iterations=30,
            regularization=1,
        )
        .numpy()
        .copy(),
    }


def capture_multi_image_deconvolution() -> Arrays:
    """Deconvolve a 48 by 48 region of the TOMM20 crop with 10 iterations.

    The PSF of each channel is the central 33 by 33 pixels of the in-focus
    plane of the packaged PSFs.
    """
    with np.load(fetch("tomm20-deconv3-raw-small"), allow_pickle=False) as archive:
        image = archive["raw"][0, 0, 40:88, 40:88].sum(axis=-2).astype(np.float64)
    with np.load(fetch("tomm20-deconv3-psf-small"), allow_pickle=False) as archive:
        psf = archive["psf_ism"][1, 16:49, 16:49]
    return {
        "source": source("brighteyes-ism"),
        "image": image,
        "psf": psf,
        "deconvolved": Deconv_lib.MultiImg_RL_FFT(psf, image, max_iter=10),
    }


CAPTURES: dict[str, Callable[[], Arrays]] = {
    "fit-maps": capture_fit_maps,
    "phasor-map": capture_phasor_map,
    "shifted-channels": capture_shifted_channels,
    "flism-irf": capture_flism_irf,
    "multi-image-deconvolution": capture_multi_image_deconvolution,
}


def main() -> None:
    """Write each capture missing from the output directory, on one CPU thread."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # the tests compare on one thread, where BLAS sums in a fixed order
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        for name, capture in CAPTURES.items():
            path = directory / f"{name}.npz"
            if path.exists():
                print(f"kept {path}")
                continue
            # mypy checks an unpacked dict against allow_pickle: bool too
            np.savez_compressed(path, **cast("dict[str, Any]", capture()))
            print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
