# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/analysis/FocusISM_lib.py at d799720.
"""A rectangle drawn by hand on an image."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backend_bases import MouseButton
from matplotlib.patches import Rectangle
from matplotlib.widgets import RectangleSelector

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.backend_bases import MouseEvent
    from matplotlib.figure import Figure
    from numpy.typing import NDArray

    Array = NDArray[Any]


class RegionSelector:
    """Select a rectangular region from an image.

    Creating the selector shows the image and waits until a rectangle is drawn
    on it with the left mouse button. `coord` then holds the corners of the
    rectangle as `[[x1, y1], [x2, y2]]`, in pixels.
    """

    fig: Figure
    ax: Axes
    coord: Array | None
    rs: RectangleSelector | None

    def __init__(self, img: Array) -> None:
        """Create a selector and wait for a region."""
        self.fig, self.ax = plt.subplots()
        m = self.ax.imshow(img)
        plt.colorbar(m, ax=self.ax)
        plt.axis("off")
        self.ax.set_title("Drag a region with mouse")

        self.coord = None
        self.rs = None

        self.select()

        while self.coord is None:
            plt.pause(1)

    def on_select(self, eclick: MouseEvent, erelease: MouseEvent) -> None:
        """Store the selected image region."""
        x1, y1 = cast("float", eclick.xdata), cast("float", eclick.ydata)
        x2, y2 = cast("float", erelease.xdata), cast("float", erelease.ydata)

        self.coord = np.asarray([[x1, y1], [x2, y2]]).astype(int)

        rect = Rectangle(
            (min(x1, x2), min(y1, y2)), np.abs(x1 - x2), np.abs(y1 - y2), fill=False
        )
        self.ax.add_patch(rect)

        assert self.rs is not None
        self.rs.set_visible(False)
        self.rs.set_active(False)

    def select(self) -> None:
        """Create the rectangle selector."""
        self.rs = RectangleSelector(
            self.ax,
            self.on_select,
            useblit=False,
            button=[MouseButton.LEFT],
            minspanx=5,
            minspany=5,
            spancoords="pixels",
            interactive=False,
        )
