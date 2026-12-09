from dataclasses import replace

import numpy as np
import pytest

from brighteyes.imaging.psf import (
    GridParameters,
    SimulationSettings,
    convert_channel_layout,
    detector_mask,
    pinhole_mask,
    simulate_spad_psf,
)


def test_channel_layout_round_trips() -> None:
    """Return the Airyscan channels after placing them on the hexagonal grid."""
    airyscan = np.arange(64.0).reshape(2, 32)
    hexagonal = convert_channel_layout(airyscan, "hexagonal")
    assert hexagonal.shape == (2, 45)
    assert np.isnan(hexagonal).sum() == 2 * 13
    np.testing.assert_array_equal(
        convert_channel_layout(hexagonal, "airyscan"), airyscan
    )


def test_channel_layout_rejects_an_unknown_layout() -> None:
    """Raise ValueError naming the two layouts for any other layout."""
    with pytest.raises(ValueError, match="'airyscan' or 'hexagonal'"):
        convert_channel_layout(np.zeros(32), "hex")  # type: ignore[arg-type]


def test_pinhole_mask_rejects_an_unknown_shape() -> None:
    """Raise ValueError naming the three shapes for any other shape."""
    with pytest.raises(ValueError, match="'square', 'circle' or 'hexagon'"):
        pinhole_mask(16, 3.0, "cirle")  # type: ignore[arg-type]


def test_sted_narrows_the_excitation() -> None:
    """Deplete the excitation around the focus and leave the STED settings alone."""
    grid = GridParameters(pixel_count=17, plane_count=1, detector_size=3)
    excitation = SimulationSettings(mask_sampling=32)
    sted = SimulationSettings(mask_sampling=32, wavelength=600.0)
    _, _, plain = simulate_spad_psf(grid, excitation, excitation, device="cpu", plane=0)
    _, _, depleted = simulate_spad_psf(
        grid, excitation, excitation, stedPar=sted, device="cpu", plane=0
    )
    centre = grid.pixel_count // 2
    ring = (centre, centre + 3)
    assert (
        depleted[ring] / depleted[centre, centre] < plain[ring] / plain[centre, centre]
    )
    assert sted.mask is None


def test_gaussian_beam_reads_its_radius() -> None:
    """Widen the focus for a narrow Gaussian beam and match a flat field for a wide one."""
    grid = GridParameters(pixel_count=33, plane_count=1, detector_size=3)

    def excitation(**settings: float | str) -> np.ndarray:
        par = SimulationSettings(mask_sampling=32, **settings)  # type: ignore[arg-type]
        return simulate_spad_psf(grid, par, par, device="cpu", plane=0)[2]

    flat = excitation()
    centre = grid.pixel_count // 2
    ring = (centre, centre + 4)
    narrow = excitation(field="Gaussian", beam_radius=1.0)
    assert narrow[ring] / narrow[centre, centre] > flat[ring] / flat[centre, centre]
    wide = excitation(field="Gaussian", beam_radius=1000.0)
    np.testing.assert_allclose(wide / wide.max(), flat / flat.max(), atol=1e-4)


@pytest.mark.parametrize("name", [None, "airyscan"])
def test_mirroring_flips_a_hexagonal_detector(name: str | None) -> None:
    """Move each channel of a hexagonal detector to the other side of its first axis."""
    grid = GridParameters(
        pixel_count=65, detector_size=5, geometry="hex", magnification=300, name=name
    )

    def centres(masks: np.ndarray) -> np.ndarray:
        weights = masks / masks.sum(axis=(0, 1))
        pixels = np.arange(grid.pixel_count) - grid.pixel_count // 2
        return np.stack(
            [
                np.einsum("ijk,i->k", weights, pixels),
                np.einsum("ijk,j->k", weights, pixels),
            ]
        )

    plain = centres(detector_mask(grid, "cpu").numpy())
    mirrored = centres(detector_mask(replace(grid, mirroring=-1), "cpu").numpy())
    # the pinholes are placed on whole pixels, so a centre can move by one
    np.testing.assert_allclose(mirrored, plain * [[1], [-1]], atol=1.0)
    assert np.abs(plain[1]).max() > 5
