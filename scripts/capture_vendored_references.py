"""Capture the results of the library functions that BrightEyes replaces.

The libraries come from the `reference` dependency group. Run the script from
the repository root with that group, naming the directory to write to:

    uv run --group reference python scripts/capture_vendored_references.py tests/data/vendored

A capture already in the directory is kept, so only missing files are written.
"""

import argparse
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from psf_generator.propagators import VectorialCartesianPropagator
from psf_generator.utils.zernike import create_special_pupil, create_zernike_aberrations
from scipy import ndimage as ndi
from skimage.draw import polygon
from skimage.filters import gaussian
from skimage.registration import phase_cross_correlation
from sklearn.metrics import r2_score
from statsmodels.nonparametric.smoothers_lowess import lowess
from torchvision.transforms.functional import rotate
from zernikepy.zernike_polynomials import lookup_table

SEED = 20261130

Arrays = dict[str, np.ndarray]


def source(*distributions: str) -> np.ndarray:
    """Name the installed distributions that produced a capture."""
    return np.array(", ".join(f"{name} {version(name)}" for name in distributions))


def capture_r2_score() -> Arrays:
    """Score three noisy predictions and two constant references."""
    rng = np.random.default_rng(SEED)
    pairs = []
    for noise in (0.1, 0.5, 2.0):
        true = rng.normal(size=200)
        pairs.append((true, true + rng.normal(scale=noise, size=200)))
    constant = np.full(200, 3.0)
    pairs += [(constant, constant.copy()), (constant, constant + 0.5)]
    arrays = {"source": source("scikit-learn")}
    for i, (true, pred) in enumerate(pairs):
        arrays[f"true_{i}"] = true
        arrays[f"pred_{i}"] = pred
        arrays[f"expected_{i}"] = np.array(r2_score(true, pred))
    return arrays


def capture_rotate() -> Arrays:
    """Rotate a channels-first stack by nearest neighbour at four angles."""
    rng = np.random.default_rng(SEED)
    image = rng.integers(1, 16, size=(25, 64, 64)).astype(np.float32)
    angles = np.array([0, 17.3, 90, -42.5])
    arrays = {"source": source("torchvision"), "image": image, "angles": angles}
    for i, angle in enumerate(angles):
        rotated = cast("torch.Tensor", rotate(torch.from_numpy(image), float(angle)))
        arrays[f"expected_{i}"] = rotated.numpy()
    return arrays


def capture_phase_cross_correlation() -> Arrays:
    """Register a two-dimensional image pair and a one-dimensional decay pair."""
    rng = np.random.default_rng(SEED)
    image = ndi.gaussian_filter(rng.poisson(20.0, size=(64, 64)).astype(float), 2)
    time = np.arange(128)
    decay = rng.poisson(500.0 * np.exp(-time / 20.0) + 5.0).astype(float)
    arrays = {"source": source("scikit-image")}
    for name, reference, shift in (
        ("2d", image, (3.25, -7.5)),
        ("1d", decay, (4.37,)),
    ):
        moving = np.real(np.fft.ifftn(ndi.fourier_shift(np.fft.fftn(reference), shift)))
        result = phase_cross_correlation(
            reference, moving, upsample_factor=100, normalization=None
        )
        arrays[f"reference_{name}"] = reference
        arrays[f"moving_{name}"] = moving
        arrays[f"shift_{name}"] = np.asarray(result[0])
        arrays[f"error_{name}"] = np.asarray(result[1])
        arrays[f"phasediff_{name}"] = np.asarray(result[2])
    return arrays


def capture_gaussian() -> Arrays:
    """Blur a float64 stack and a uint16 stack along all but the channel axis."""
    rng = np.random.default_rng(SEED)
    images: Arrays = {
        "float": rng.poisson(10.0, size=(32, 32, 25)).astype(np.float64),
        "uint16": rng.poisson(1000.0, size=(32, 32, 25)).astype(np.uint16),
    }
    arrays = {"source": source("scikit-image")}
    for name, image in images.items():
        arrays[f"image_{name}"] = image
        arrays[f"expected_{name}"] = np.asarray(
            gaussian(image, sigma=1.5, channel_axis=-1)
        )
    return arrays


def capture_polygon() -> Arrays:
    """Fill the hexagonal pinholes of three detector simulations."""
    arrays = {"source": source("scikit-image")}
    for i, (n, radius) in enumerate(((16, 4.0), (33, 10.5), (32, 20.0))):
        rows = np.array([-1, 0, 1, 1, 0, -1]) * radius * np.cos(np.deg2rad(30)) + n // 2
        cols = (
            np.array([1, 2, 1, -1, -2, -1]) * radius * np.sin(np.deg2rad(30)) + n // 2
        )
        rr, cc = polygon(rows, cols, shape=(n, n))
        arrays[f"rows_{i}"] = rows
        arrays[f"cols_{i}"] = cols
        arrays[f"shape_{i}"] = np.array([n, n])
        arrays[f"rr_{i}"] = np.asarray(rr)
        arrays[f"cc_{i}"] = np.asarray(cc)
    return arrays


def capture_lowess() -> Arrays:
    """Smooth three noisy sigmoid curves on even, random and repeated positions."""
    rng = np.random.default_rng(SEED)
    positions = (
        np.linspace(0, 1, 500),
        np.sort(rng.uniform(0, 1, 500)),
        np.sort(rng.integers(0, 200, 500)) / 200,
    )
    arrays = {"source": source("statsmodels")}
    for i, x in enumerate(positions):
        y = 1 / (1 + np.exp((x - 0.5) * 20)) + rng.normal(scale=0.05, size=x.size)
        fitted = lowess(y, x, is_sorted=True, frac=0.05, it=0)
        arrays[f"x_{i}"] = x
        arrays[f"y_{i}"] = y
        arrays[f"expected_{i}"] = np.asarray(fitted)[:, 1]
    return arrays


def capture_zernike() -> Arrays:
    """Build Zernike aberrations, the special pupils and the Zernike names."""
    arrays = {"source": source("psf-generator", "zernikepy")}
    cases = [
        (coefficients, n_pix)
        for coefficients in ([0, 0, 0, 0, 0.3], [0.1, -0.2, 0, 0.05, 0, 0, 0.4])
        for n_pix in (64, 200)
    ]
    for i, (coefficients, n_pix) in enumerate(cases):
        tensor = torch.tensor(coefficients, dtype=torch.float32)
        aberrations = create_zernike_aberrations(tensor, n_pix, "cartesian")
        arrays[f"coefficients_{i}"] = tensor.numpy()
        arrays[f"n_pix_{i}"] = np.array(n_pix)
        arrays[f"aberrations_{i}"] = aberrations.numpy()
    pupil_names = ["vortex", "halfmoon-h", "halfmoon-v", "tophat"]
    arrays["pupil_names"] = np.array(pupil_names)
    arrays["pupil_flat"] = create_special_pupil(64, None).numpy()
    for j, name in enumerate(pupil_names):
        arrays[f"pupil_{j}"] = create_special_pupil(64, name).numpy()
    arrays["names"] = np.array(list(lookup_table))
    arrays["indices"] = np.array(list(lookup_table.values()))
    return arrays


def capture_propagator() -> Arrays:
    """Compute the focus fields of three propagators set up as `simulate_psf` does."""
    gamma, beta, n = np.deg2rad(45.0), np.deg2rad(90.0), 1.5
    common = {
        "apod_factor": True,
        "n_pix_psf": 48,
        "fov": 48 * 40.0,
        "n_pix_pupil": 64,
        "na": 1.4,
        "n_i0": n,
        "wavelength": 485.0 / n,
        "e0x": np.cos(gamma),
        "e0y": np.sin(gamma) * np.exp(1j * beta),
    }
    zernike = torch.zeros(13)
    zernike[[4, 7, 12]] = torch.as_tensor([0.5, -0.3, 0.2]).float()
    cases: list[dict[str, Any]] = [
        {"defocus_min": 0.0, "defocus_max": 0.0, "n_defocus": 1},
        {
            "defocus_min": -300.0,
            "defocus_max": 300.0,
            "n_defocus": 3,
            "envelope": 0.7,
            "special_phase_mask": "vortex",
        },
        {
            "defocus_min": -150.0,
            "defocus_max": 150.0,
            "n_defocus": 2,
            "zernike_coefficients": zernike,
        },
    ]
    arrays = {"source": source("psf-generator")}
    for i, case in enumerate(cases):
        kwargs = common | case
        propagator = VectorialCartesianPropagator(**kwargs, device="cpu")
        arrays[f"field_{i}"] = propagator.compute_focus_field().numpy()
        for key, value in kwargs.items():
            arrays[f"kwargs_{i}_{key}"] = np.asarray(value)
    return arrays


CAPTURES: dict[str, Callable[[], Arrays]] = {
    "r2_score": capture_r2_score,
    "rotate": capture_rotate,
    "phase_cross_correlation": capture_phase_cross_correlation,
    "gaussian": capture_gaussian,
    "polygon": capture_polygon,
    "lowess": capture_lowess,
    "zernike": capture_zernike,
    "propagator": capture_propagator,
}


def main() -> None:
    """Write each capture missing from the output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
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
