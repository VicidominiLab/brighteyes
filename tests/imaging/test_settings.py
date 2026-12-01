import numpy as np

from brighteyes.imaging.psf import GridParameters, SimulationSettings, estimate_grid


def _spot_dataset() -> np.ndarray:
    """Return the channels of a 5 by 5 detector imaging one spot, each shifted."""
    y, x = np.mgrid[:41, :41] - 20
    channels = [
        np.exp(-((x - 1.5 * i) ** 2 + (y - 1.5 * j) ** 2) / 8)
        for i in range(-2, 3)
        for j in range(-2, 3)
    ]
    return np.stack(channels, axis=-1)


def test_settings_fields_are_spelled_out() -> None:
    """Derive the field of view from the spelled-out pixel size and count."""
    assert GridParameters(pixel_size=40, pixel_count=101).field_of_view == 40 * 101


def test_derived_values_follow_a_changed_field() -> None:
    """Recompute the derived values after a field is set, as the notebooks do."""
    grid = GridParameters(pixel_size=40, pixel_count=101)
    grid.pixel_count = 51
    grid.detector_size = 7
    assert grid.field_of_view == 40 * 51
    assert grid.channel_count == 49
    settings = SimulationSettings(na=1.4, wavelength=500.0)
    settings.wavelength = 600.0
    assert settings.airy_unit == 1.22 * 600.0 / 1.4


def test_estimate_grid_leaves_the_input_alone() -> None:
    """Return the estimated detector geometry on a new grid."""
    grid = GridParameters(pixel_size=40, pixel_count=41)
    estimate = estimate_grid(_spot_dataset(), grid, 485.0, 600.0, 1.4)
    assert estimate.grid is not grid
    assert (grid.rotation, grid.mirroring, grid.magnification) == (0, 1, 450)
    assert estimate.grid.magnification != grid.magnification


def test_settings_print_one_aligned_line_per_field() -> None:
    """Print each field on its own line, the values aligned after the names."""
    grid_lines = str(GridParameters()).splitlines()
    assert grid_lines[0] == f"{'pixel_size':<14} 40.00"
    assert "detector_pixel_size 50000.00" in grid_lines
    assert grid_lines[-1] == f"{'name':<14} None"
    settings_lines = str(SimulationSettings()).splitlines()
    assert len(settings_lines) == 16
    assert f"{'wavelength':<14} 485.0" in settings_lines
