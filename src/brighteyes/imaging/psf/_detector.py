# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/simulation/detector.py at d799720.
"""Detector masks and coordinate transforms."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, TypeAlias, cast

import numpy as np
import torch
from numpy.typing import NDArray

from ...common import partial_convolution
from ._polygon import polygon
from ._rotate import rotate_nearest

if TYPE_CHECKING:
    from ._psf import GridParameters

Array = NDArray[np.int64]
FloatArray = NDArray[np.float64]
PinholeShape: TypeAlias = Literal["square", "circle", "hexagon"]

# the position of each Airyscan channel among the 45 of the hexagonal grid
_AIRYSCAN_POSITIONS = [
    22, 28, 29, 23, 16, 15, 21, 27, 34, 35, 36, 30, 24, 17, 10, 9,
    8, 14, 20, 26, 33, 41, 42, 37, 31, 18, 11, 3, 2, 7, 13, 19,
]  # fmt: skip


def pinhole_mask(
    size: int, radius: float, shape: PinholeShape
) -> NDArray[np.int64] | FloatArray:
    """Return the binary mask of one pinhole on a square grid of `size` pixels.

    A square pinhole spans `radius` pixels on each side of the centre, and a
    circle or a regular hexagon has `radius` as its radius. The square and the
    circle are integer masks; the hexagon is a float mask.

    Raises
    ------
    ValueError
        If `shape` is not one of the three shapes.
    """
    x = np.arange(-(size // 2), size // 2 + np.mod(size, 2))
    xx, yy = np.meshgrid(x, x)
    match shape:
        case "square":
            return np.where(
                np.logical_and(np.abs(xx) < radius, np.abs(yy) < radius), 1, 0
            )
        case "circle":
            return np.where(np.sqrt(xx**2 + yy**2) < radius, 1, 0)
        case "hexagon":
            corners_x = np.array([-1, 0, 1, 1, 0, -1]) * radius * np.cos(np.deg2rad(30))
            corners_y = (
                np.array([1, 2, 1, -1, -2, -1]) * radius * np.sin(np.deg2rad(30))
            )
            hexagon = np.zeros((size, size))
            hexagon[
                polygon(corners_x + size // 2, corners_y + size // 2, (size, size))
            ] = 1
            return hexagon.T
        case _:
            raise ValueError("pinhole shape must be 'square', 'circle' or 'hexagon'")


def _rectangular_grid(n: int, x: NDArray[np.int64]) -> FloatArray:
    """Return coordinates for a rectangular grid."""
    grid = np.empty((n, n, 2))

    for n_i, i in enumerate(x):
        for n_j, j in enumerate(x):
            grid[n_i, n_j] = np.array([i, j])

    coordinates = grid.reshape(-1, 2).T

    return coordinates


def _hexagonal_grid(n: int, x: NDArray[np.int64]) -> FloatArray:
    """Return coordinates for a hexagonal grid."""
    grid = np.empty((n, n, 2))

    for n_i, i in enumerate(x):
        for n_j, j in enumerate(x):
            grid[n_i, n_j] = np.array([0.5 * np.sqrt(3) * i, j - 0.5 * (i % 2)])

    coordinates = grid.reshape(-1, 2).T

    condition = np.abs(coordinates[1]) <= (n // 2)
    idx = np.argwhere(condition).flatten()
    coordinates = coordinates[:, idx]

    return coordinates


def detector_coordinates(n: int, geometry: Literal["rect", "hex"]) -> FloatArray:
    """Return the centres of the pinholes of a detector `n` pinholes wide.

    The two rows hold the coordinates of each pinhole in units of the pinhole
    pitch, on a rectangular or a hexagonal grid.

    Raises
    ------
    ValueError
        If `geometry` is neither `"rect"` nor `"hex"`.
    """
    x = np.arange(-(n // 2), n // 2 + 1)
    match geometry:
        case "rect":
            return _rectangular_grid(n, x)
        case "hex":
            return _hexagonal_grid(n, x)
        case _:
            raise ValueError("Detector geometry not valid. Select 'rect' or 'hex'.")


def _place_pinholes(
    s: Array,
    nx: int,
    mag: float,
    pxsize: float,
    pxdim: float,
    pinhole_shape: PinholeShape,
    device: torch.device | str,
) -> torch.Tensor:
    """Build a detector mask from pinhole centers and shape."""
    radius = pxdim / mag / pxsize / 2
    nch = s.shape[1]

    img = torch.zeros((nx, nx, nch)).to(device)
    c = s + nx // 2

    for k in range(s.shape[1]):
        img[c[0, k], c[1, k], k] = 1

    pinhole_tensor = torch.from_numpy(pinhole_mask(nx, radius, pinhole_shape)).to(
        device
    )

    detector = partial_convolution(img, pinhole_tensor, "ijk", "ij", "ij")

    return detector


def _channel_positions(grid: GridParameters) -> FloatArray:
    """Return the centre of each channel of `grid`, in units of the pinhole pitch."""
    if grid.name == "airyscan":
        return convert_channel_layout(detector_coordinates(7, "hex"), "airyscan")
    return detector_coordinates(
        cast("int", grid.detector_size),
        cast("Literal['rect', 'hex']", grid.geometry),
    )


def _fills_a_rectangle(grid: GridParameters) -> bool:
    """Return whether the channels of `grid` sit on every position of a rectangle."""
    return grid.geometry == "rect" and grid.name != "airyscan"


def _transform_detector(
    gridPar: GridParameters, detector: torch.Tensor
) -> torch.Tensor:
    """Apply the grid's mirroring and rotation to a detector mask.

    Only a rectangular detector is mirrored here: the channels of the other
    detectors fill no rectangle, and `detector_mask` places their pinholes
    already mirrored.
    """
    Nch = detector.shape[-1]

    spad_rot = detector.clone()

    if gridPar.mirroring == -1 and _fills_a_rectangle(gridPar):
        if np.ndim(gridPar.detector_size) == 0:
            nx = ny = cast("int", gridPar.detector_size)
        else:
            nx, ny = cast("tuple[int, int]", gridPar.detector_size)

        pixels = gridPar.pixel_count
        spad_rot = spad_rot.reshape(pixels, pixels, nx, ny)
        spad_rot = torch.flip(spad_rot, dims=[-1])
        spad_rot = spad_rot.reshape(pixels, pixels, Nch)

    if gridPar.rotation != 0:
        theta = np.rad2deg(gridPar.rotation)
        spad_rot = torch.movedim(spad_rot, -1, 0)
        spad_rot = rotate_nearest(spad_rot, theta)
        spad_rot = torch.movedim(spad_rot, 0, -1)

    spad_rot[spad_rot < 1e-2] = 0

    return spad_rot


def detector_mask(grid: GridParameters, device: torch.device | str) -> torch.Tensor:
    """Return the mask of each detector channel in the image plane.

    The masks are the pinholes of the detector that `grid` describes, imaged
    through its magnification onto its pixels, then mirrored and rotated as
    `grid` says. The last axis indexes the channels.
    """
    s = _channel_positions(grid) * grid.detector_pitch
    if grid.mirroring == -1 and not _fills_a_rectangle(grid):
        s[1] = -s[1]

    s = np.round(s / grid.magnification / grid.pixel_size).astype("int")

    detector = _place_pinholes(
        cast("Array", s),
        grid.pixel_count,
        grid.magnification,
        grid.pixel_size,
        grid.detector_pixel_size,
        grid.pinhole_shape,
        device,
    )

    return _transform_detector(grid, detector)


def convert_channel_layout(
    data: FloatArray, to: Literal["airyscan", "hexagonal"]
) -> FloatArray:
    """Reorder the channels on the last axis between the two Airyscan layouts.

    The Airyscan detector has 32 channels, which sit at 32 of the 45 positions
    of a hexagonal grid seven pinholes wide. `"airyscan"` takes those 32
    channels out of data on the hexagonal grid, and `"hexagonal"` places the
    32 channels on the grid, filling the other 13 positions with NaN.

    Raises
    ------
    ValueError
        If `to` is neither `"airyscan"` nor `"hexagonal"`.
    """
    match to:
        case "airyscan":
            return data[..., _AIRYSCAN_POSITIONS]
        case "hexagonal":
            hexagonal = np.full(data.shape[:-1] + (45,), np.nan)
            hexagonal[..., _AIRYSCAN_POSITIONS] = data
            return hexagonal
        case _:
            raise ValueError("to must be 'airyscan' or 'hexagonal'")
