import matplotlib.pyplot as plt
import numpy as np
import torch

from brighteyes.imaging.birfi import birfi
from brighteyes.imaging.simulator import simulate_image
from brighteyes.plotting import plot_birfi_forward_model


def test_simulated_images_compare_without_raising() -> None:
    """Compare two simulated images as distinct records instead of raising."""
    phantom = np.ones((8, 8))
    psf = np.ones((3, 3, 2))
    assert simulate_image(phantom, psf) != simulate_image(phantom, psf)


def test_birfi_record_holds_the_plotted_curve() -> None:
    """Draw the forward model that the BIRFI record holds, computing nothing."""
    t = np.arange(64.0)
    decays = np.stack(
        [
            100 * np.exp(-np.clip(t - start, 0, None) / 6) * (t >= start) + 2
            for start in (8, 10)
        ],
        axis=1,
    )
    result = birfi(torch.from_numpy(decays), 0.5, "cpu", steps=20, rl_iterations=3)
    plt.close("all")
    fig, _ = plot_birfi_forward_model(result)
    green = [
        line.get_ydata()
        for axes in fig.axes
        for line in axes.lines
        if line.get_color() == "g"
    ]
    plt.close("all")
    np.testing.assert_array_equal(np.stack(green, axis=1), result.forward_model.numpy())
