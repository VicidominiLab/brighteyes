# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/simulation/Tubulin_sim.py at d799720.
"""Tubulin phantom simulation utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from collections.abc import Sequence

FloatArray = NDArray[np.float64]


@dataclass(kw_only=True)
class TubulinSettings:
    """The parameters of a simulated tubulin phantom.

    Attributes
    ----------
    pixel_size
        The lateral size of a pixel, in nanometres.
    image_size
        The number of pixels along each lateral axis.
    plane_count
        The number of axial planes, 1 for a 2D phantom.
    plane_spacing
        The axial size of a pixel, relative to its lateral size.
    filament_count
        The number of filaments.
    filament_radius
        The radius of a filament, in nanometres.
    filament_intensity_range
        The smallest and the largest brightness of a filament.
    """

    pixel_size: float = 5
    image_size: int = 256
    plane_count: int = 1
    plane_spacing: float = 1
    filament_count: int = 10
    filament_radius: float = 10
    filament_intensity_range: Sequence[float] = (1, 1)


def theta_variation(z: int) -> tuple[float, float, float, float, float, float, float]:
    """Return angular parameters for filament growth."""
    initial_theta_xy = 0
    initial_theta_variation_xy = 2 * np.pi / 20
    theta_variation_xy = 2 * np.pi / 50
    theta_xy_boundaries = np.pi / 4
    initial_theta_variation_xz: float
    theta_variation_xz: float

    if z == 1:
        initial_theta_xz = 0
        initial_theta_variation_xz = 0
        theta_variation_xz = 0
    else:
        initial_theta_xz = 0
        initial_theta_variation_xz = 2 * np.pi / 100
        theta_variation_xz = np.pi / 50

    return (
        initial_theta_xy,
        initial_theta_variation_xy,
        theta_variation_xy,
        theta_xy_boundaries,
        initial_theta_xz,
        initial_theta_variation_xz,
        theta_variation_xz,
    )


def ellipsoid(
    xC: Any,
    yC: Any,
    zC: Any,
    xR: Any,
    yR: Any,
    zR: Any,
    cIn: Any,
    rIn: Any,
    dIn: Any,
) -> NDArray[np.bool_]:
    """Return points inside an ellipsoid."""
    elipsoidVol = (rIn - xC) ** 2 / xR**2 + (cIn - yC) ** 2 / yR**2 + (
        dIn - zC
    ) ** 2 / zR**2 <= 1
    return cast("NDArray[np.bool_]", elipsoidVol)


def tubulin_phantom(tub: TubulinSettings) -> FloatArray:
    """Generate a two- or three-dimensional tubulin phantom."""
    phTub = np.zeros(
        (tub.image_size, tub.image_size, tub.plane_count)
    )  # Phantom initialization
    ps = tub.pixel_size

    xR = tub.filament_radius / ps  # the radius of the filament in pixels
    yR = tub.filament_radius / ps
    zR = tub.filament_radius / (ps * tub.plane_spacing)

    cIn, rIn, dIn = np.meshgrid(
        np.arange(0, tub.image_size),
        np.arange(0, tub.image_size),
        np.arange(1, tub.plane_count + 1),
    )

    xy_0, xy_0_var, xy_var, xy_bound, xz_0, xz_0_var, xz_var = theta_variation(
        tub.plane_count
    )

    for i in range(tub.filament_count):
        currIntensity: Any
        currIntensity = tub.filament_intensity_range[0] + (
            tub.filament_intensity_range[1] - tub.filament_intensity_range[0]
        ) * np.random.rand(1, 1)
        theta_xy: Any = xy_0 - xy_0_var + 2 * xy_0_var * np.random.rand(1)
        theta_xz: Any = xz_0 - xz_0_var + 2 * xz_0_var * np.random.rand(1)

        xyC: Any = np.random.random_integers(0, tub.image_size, 2)
        yC = xyC[1]
        xC: Any = 1
        zC: Any = np.random.random_integers(0, tub.plane_count, 1)
        zC = math.ceil(tub.plane_count / 2)

        elipsoid_vol = ellipsoid(xC, yC, zC, xR, yR, zR, cIn, rIn, dIn)

        phTub[elipsoid_vol] = currIntensity[0]
        max_iterations = tub.image_size * 2

        for j in range(max_iterations):
            #       Calculate the next coord
            next_theta_xy = theta_xy - xy_var + 2 * xy_var * np.random.rand(1)
            next_theta_xz = theta_xz - xz_var + 2 * xz_var * np.random.rand(1)
            next_xC = xC + xR * np.cos(next_theta_xy)
            next_yC = yC + yR * np.sin(next_theta_xy)
            next_zC = zC + zR * np.sin(next_theta_xz)

            if (
                next_xC < 0
                or next_xC > tub.image_size
                or next_yC < 0
                or next_yC > tub.image_size
            ):
                print(
                    "tubulin filament out of the boundaries",
                    next_xC,
                    next_yC,
                    tub.image_size,
                )
                break

            if next_zC < 0 or next_zC > tub.plane_count:
                theta_xy = next_theta_xy
                theta_xz = next_theta_xz + np.pi
                xC = next_xC
                yC = next_yC

            if next_theta_xy < -xy_bound or next_theta_xy > xy_bound:
                theta_xy = next_theta_xy - xy_var * np.sign(next_theta_xy)
                theta_xz = next_theta_xz
                xC = next_xC
                yC = next_yC
                zC = next_zC

            elipsoid_vol = ellipsoid(
                next_xC, next_yC, next_zC, xR, yR, zR, cIn, rIn, dIn
            )

            # set the volume to the target intensity
            phTub[elipsoid_vol] = currIntensity[0]

            theta_xy = next_theta_xy
            theta_xz = next_theta_xz
            xC = next_xC
            yC = next_yC
            zC = next_zC

    return phTub
