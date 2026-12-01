# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/Graph_lib.py at d799720.
# Origin: VicidominiLab/BrightEyes-FLISM, src/brighteyes_flism/tools_phasor.py at 85f0d96.
"""Color maps, and the colors of images that show intensity and a second value."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import matplotlib as mpl
import numpy as np
from matplotlib.colors import ListedColormap, hsv_to_rgb

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

    Array = NDArray[Any]
    FloatArray = NDArray[np.float64]

_hot = mpl.colormaps["hot"].resampled(256)
_hot_array = _hot(np.linspace(0, 1, 256))

_bluehot = _hot_array.copy()
_bluehot[:, 0] = _hot_array[:, 2]
_bluehot[:, 2] = _hot_array[:, 0]

bluehot = ListedColormap(_bluehot)

_greenhot = _hot_array.copy()
_greenhot[:, 0] = _hot_array[:, 1]
_greenhot[:, 1] = _hot_array[:, 0]

greenhot = ListedColormap(_greenhot)


def _equal_luminance_colors(colormap: str) -> FloatArray:
    """Return the RGB colors of a color map, each scaled to the same luminance.

    A color is scaled up to the luminance of the brightest color, unless one
    of its channels would pass 1 first. A black color stays black.
    """
    cmap = mpl.colormaps[colormap]
    colors = cmap(np.arange(cmap.N))[:, :3]
    luminance = (299 * colors[:, 0] + 587 * colors[:, 1] + 114 * colors[:, 2]) / 1000
    max_luminance = np.max(luminance)
    for index, value in enumerate(luminance):
        if value > 0:
            colors[index] *= min(
                max_luminance / value, 1.0 / max(np.max(colors[index]), 1e-12)
            )
    return cast("FloatArray", colors)


@dataclass
class ColorMap2D:
    """Map intensity and a second value to RGB colors.

    Attributes
    ----------
    value_range
        The values of the second variable at the two ends of the color map.
    intensity_range
        The intensities shown as black and at full brightness.
    equalize
        Whether to scale each color of the map to the same luminance.
    colormap
        The name of the matplotlib color map.
    """

    value_range: Sequence[float] = (0, 1)
    intensity_range: Sequence[float] = (0, 1)
    equalize: bool = True
    colormap: str = "rainbow"

    def image(self, intensity_map: Array, variable_map: Array) -> Array:
        """Map intensity and a second variable to RGB values."""
        output = np.zeros(intensity_map.shape + (3,))

        intensity = np.clip(
            intensity_map, self.intensity_range[0], self.intensity_range[1]
        )
        intensity = (intensity - self.intensity_range[0]) / (
            self.intensity_range[1] - self.intensity_range[0]
        )

        cmap = mpl.colormaps[self.colormap]
        N = cmap.N
        if self.equalize:
            cmapArray = _equal_luminance_colors(self.colormap)
        else:
            cmapArray = cmap(np.arange(N))[:, :3]

        # get index of color map for lifetime
        variable = np.clip(variable_map, self.value_range[0], self.value_range[1])
        idx = (
            np.floor(
                (variable - self.value_range[0])
                / (self.value_range[1] - self.value_range[0])
                * N
            )
        ).astype(int)
        idx = np.clip(idx, 0, N - 1)
        for k in range(3):
            output[:, :, k] = np.take(cmapArray[:, k], idx) * intensity

        return output

    def colorbar(self, n: int) -> Array:
        """Build an RGB color bar."""
        LG = np.linspace(self.value_range[0], self.value_range[1], num=n)
        VarGradient = np.tile(LG, (n, 1))

        IG = np.linspace(self.intensity_range[0], self.intensity_range[1], num=n)
        IntensityGradient = np.transpose(np.tile(IG, (n, 1)))

        RGB_colormap = self.image(IntensityGradient, VarGradient)
        RGB_colormap = np.moveaxis(RGB_colormap, 0, 1)

        return RGB_colormap


def lifetime_colors(
    intensity: Array, lifetime: Array, params: dict[str, Any]
) -> FloatArray:
    """Map intensity and lifetime values to RGB colors."""
    sz = intensity.shape

    Hp = np.minimum(np.maximum(lifetime, params["minTau"]), params["maxTau"])

    Hn = ((Hp - params["minTau"]) / (params["maxTau"] - params["minTau"])) * params[
        "satFactor"
    ]
    Sn = np.ones(Hp.shape)
    Vn = (intensity - params["minInt"]) / (params["maxInt"] - params["minInt"])

    HSV = np.empty((sz[0], sz[1], 3))

    if params["invertColormap"] == True:
        Hn = params["satFactor"] - Hn

    Hn[np.not_equal(lifetime, Hp)] = params["outOfBoundsHue"]

    HSV[:, :, 0] = Hn.astype("float64")
    HSV[:, :, 1] = Sn.astype("float64")
    HSV[:, :, 2] = Vn.astype("float64")

    RGB = hsv_to_rgb(HSV)

    return RGB
