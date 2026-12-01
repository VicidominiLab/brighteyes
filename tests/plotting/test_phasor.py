"""Check the phasor figures."""

import matplotlib.pyplot as plt
import numpy as np

from brighteyes.plotting import plot_single_phasor


def test_single_phasor_draws_without_axes() -> None:
    """Draw a histogram's phasor points on new axes when no axes are given."""
    plt.close("all")
    try:
        plot_single_phasor(np.array([4.0, 3.0, 2.0, 1.0]))
        axes = plt.gca()
        assert len(axes.lines) == 3
        assert axes.get_xlim() == (-10, 10)
        assert axes.get_ylim() == (-10, 10)
    finally:
        plt.close("all")
