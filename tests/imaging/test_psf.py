import numpy as np
import pytest

from brighteyes.imaging.psf import (
    GridParameters,
    SimulationSettings,
    convert_channel_layout,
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
