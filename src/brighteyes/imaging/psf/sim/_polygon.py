# Origin: scikit-image/scikit-image, skimage/draw/_draw.pyx and skimage/_shared/geometry.pxd at v0.26.0.
# SPDX-License-Identifier: BSD-3-Clause
# Copyright: 2009-2022 the scikit-image team. See brighteyes/common/LICENSE-scikit-image.
"""Pixels inside a polygon."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike, NDArray


def polygon(
    rows: ArrayLike, cols: ArrayLike, shape: tuple[int, int]
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Return the row and column indices of the pixels inside a polygon.

    A pixel belongs to the polygon when its centre lies inside it, on an edge
    or within 1e-12 of a vertex, by the even-odd rule. Pixels outside an
    array of `shape` are left out. The indices come in row-major order.

    Parameters
    ----------
    rows, cols
        Coordinates of the vertices, in order around the polygon.
    """
    r = np.asarray(rows, dtype=np.float64)
    c = np.asarray(cols, dtype=np.float64)
    first_row, last_row = int(max(0, r.min())), min(shape[0] - 1, math.ceil(r.max()))
    first_col, last_col = int(max(0, c.min())), min(shape[1] - 1, math.ceil(c.max()))
    rr, cc = (
        axis.ravel()
        for axis in np.meshgrid(
            np.arange(first_row, last_row + 1, dtype=np.intp),
            np.arange(first_col, last_col + 1, dtype=np.intp),
            indexing="ij",
        )
    )

    # vertex i relative to each pixel centre, and vertex i - 1 before it
    x0 = c - cc[:, None]
    y0 = r - rr[:, None]
    x1 = np.roll(x0, 1, axis=1)
    y1 = np.roll(y0, 1, axis=1)
    eps = 1e-12
    vertex = ((-eps < x0) & (x0 < eps) & (-eps < y0) & (y0 < eps)).any(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        crossing = (x0 * y1 - x1 * y0) / (y1 - y0)
    right = (((y0 > 0) != (y1 > 0)) & (crossing > 0)).sum(axis=1)
    left = (((y0 < 0) != (y1 < 0)) & (crossing < 0)).sum(axis=1)
    # an odd count on one side only puts the pixel on an edge, on both inside
    inside = vertex | (right % 2 == 1) | (left % 2 == 1)
    return rr[inside], cc[inside]
