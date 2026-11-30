from pathlib import Path
from typing import Any

import numpy as np
import torch

from brighteyes.imaging.psf.sim._polygon import polygon
from brighteyes.imaging.psf.sim._propagator import VectorialCartesianPropagator
from brighteyes.imaging.psf.sim._zernike import (
    ZERNIKE_NAMES,
    create_special_pupil,
    create_zernike_aberrations,
)

VENDORED = Path(__file__).resolve().parents[1] / "data" / "vendored"


def test_polygon_matches_scikit_image() -> None:
    """Fill the same pixels as scikit-image, including a hexagon larger than its array."""
    with np.load(VENDORED / "polygon.npz") as data:
        for i in range(3):
            shape = data[f"shape_{i}"]
            rr, cc = polygon(
                data[f"rows_{i}"], data[f"cols_{i}"], (int(shape[0]), int(shape[1]))
            )
            assert np.array_equal(rr, data[f"rr_{i}"])
            assert np.array_equal(cc, data[f"cc_{i}"])


def test_zernike_matches_psf_generator() -> None:
    """Build the same Zernike aberrations and special pupils as psf-generator."""
    with np.load(VENDORED / "zernike.npz") as data:
        for i in range(4):
            aberrations = create_zernike_aberrations(
                torch.from_numpy(data[f"coefficients_{i}"]),
                int(data[f"n_pix_{i}"]),
                "cartesian",
            )
            assert torch.equal(aberrations, torch.from_numpy(data[f"aberrations_{i}"]))
        flat = create_special_pupil(64, None)
        assert torch.equal(flat, torch.from_numpy(data["pupil_flat"]))
        for j, name in enumerate(data["pupil_names"]):
            pupil = create_special_pupil(64, str(name))
            assert torch.equal(pupil, torch.from_numpy(data[f"pupil_{j}"]))


def test_zernike_names_match_zernikepy() -> None:
    """List zernikepy's Zernike names in its order with the same indices."""
    with np.load(VENDORED / "zernike.npz") as data:
        expected = [
            (str(name), int(index))
            for name, index in zip(data["names"], data["indices"], strict=True)
        ]
    assert list(ZERNIKE_NAMES.items()) == expected


def test_propagator_matches_psf_generator() -> None:
    """Compute the same focus fields as psf-generator's vectorial propagator."""
    with np.load(VENDORED / "propagator.npz") as data:
        for i in range(3):
            prefix = f"kwargs_{i}_"
            kwargs: dict[str, Any] = {
                key.removeprefix(prefix): (
                    torch.from_numpy(data[key]) if data[key].ndim else data[key].item()
                )
                for key in data.files
                if key.startswith(prefix)
            }
            field = VectorialCartesianPropagator(**kwargs).compute_focus_field()
            assert torch.equal(field, torch.from_numpy(data[f"field_{i}"]))
