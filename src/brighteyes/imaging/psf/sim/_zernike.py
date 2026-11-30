# Origin: yanyan-liu/ZernikePy, zernikepy/zernike_polynomials.py at 0.0.5.
# Origin: Biomedical-Imaging-Group/psf_generator, src/psf_generator/utils/zernike.py at 0.0.2.
# SPDX-License-Identifier: MIT
# Copyright (c) 2024 Yan Liu. See LICENSE-zernikepy.
# Copyright (c) 2024 Biomedical Imaging Group, EPFL. See LICENSE-psf-generator.
"""Zernike polynomials and the pupil phases built from them."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.special import binom

Array = NDArray[np.float64]

ZERNIKE_NAMES: dict[str, int] = {
    "piston": 0,
    "vertical tilt": 1,
    "horizontal tilt": 2,
    "oblique astigmatism": 3,
    "defocus": 4,
    "vertical astigmatism": 5,
    "vertical trefoil": 6,
    "vertical coma": 7,
    "horizontal coma": 8,
    "oblique trefoil": 9,
    "oblique quadrafoil": 10,
    "oblique secondary astigmatism": 11,
    "primary spherical": 12,
    "vertical secondary astigmatism": 13,
    "vertical quadrafoil": 14,
}


def zernike_polynomials(
    mode: int | str = "defocus",
    select: str | list[int | str] | None = None,
    size: int = 128,
) -> Array:
    """Return Zernike polynomials sampled on a square grid of `size` pixels.

    The polynomials are zero outside the disk inscribed in the grid. A single
    polynomial comes as an array of shape `(size, size)`, several as a stack
    of shape `(size, size, count)` in increasing OSA order.

    Parameters
    ----------
    mode
        OSA index of the polynomial, or its name in `ZERNIKE_NAMES`.
    select
        `None` for the polynomial `mode` alone, `"all"` for every polynomial
        up to `mode`, or a list of indices or names, none above `mode`.

    Raises
    ------
    ValueError
        If a mode is negative or an unknown name, a selected mode is above
        `mode`, or `select` holds a single mode other than `mode`.
    TypeError
        If `size` is not a nonnegative integer or a mode is neither an
        integer nor a string.
    IndexError
        If `select` selects no mode.
    """
    orders = validate_inputs(mode, select, size)
    order_max = orders[-1]
    radius = size / 2
    rho, phi = create_mesh(size, radius)
    n = 0
    pairs = []
    break_loop = False
    while not break_loop:
        for ell in range(-n, n + 1, 2):
            j = (n * (n + 2) + ell) / 2
            if j in orders:
                pairs.append((n, ell))
            if j > order_max:
                break_loop = True
        n += 1

    if len(pairs) == 0:
        raise ValueError(f"No Zernike polynomial of mode(s): {orders} found")
    if len(pairs) == 1:
        n, ell = pairs[0]
        return zernike_nl(n, ell, rho, phi, radius)
    return np.dstack([zernike_nl(n, ell, rho, phi, radius) for (n, ell) in pairs])


def zernike_nl(n: int, ell: int, rho: Array, phi: Array, radius: float) -> Array:
    """Return the Zernike polynomial of radial order `n` and azimuthal order `ell`.

    Parameters
    ----------
    ell
        Signed azimuthal order: the cosine term for `ell >= 0`, the sine term
        otherwise.
    rho, phi
        Polar coordinates of the samples.
    radius
        Radius of the disk outside which the polynomial is zero.
    """
    m = abs(ell)
    radial = np.zeros_like(rho)
    for k in np.arange(0, (n - m) / 2 + 1):
        radial = radial + (-1) ** k * binom(n - k, k) * binom(
            n - 2 * k, (n - m) / 2 - k
        ) * (rho / radius) ** (n - 2 * k)

    zernike = np.where(rho <= radius, radial, 0)
    zernike *= np.cos(m * phi) if ell >= 0 else np.sin(m * phi)
    return zernike


def create_mesh(size: int, radius: float) -> tuple[Array, Array]:
    """Return the polar coordinates of a square grid spanning `radius` each way."""
    x = np.linspace(-radius, radius, size)
    y = np.linspace(-radius, radius, size)
    xx, yy = np.meshgrid(x, y, indexing="xy")
    rho = np.sqrt(xx**2 + yy**2)
    phi = np.angle(xx + 1j * yy)
    return rho, phi


def validate_mode(mode: int | str) -> int:
    """Return the OSA index of a mode given by index or by name.

    Raises
    ------
    ValueError
        If the index is negative or the name unknown.
    TypeError
        If `mode` is neither an integer nor a string.
    """
    if type(mode) is int:
        if mode < 0:
            raise ValueError("please provide a nonnegative integer!")
        return mode
    if type(mode) is str:
        index = ZERNIKE_NAMES.get(mode.lower())
        if index is None:
            raise ValueError(
                f"Invalid name {mode} for the mode. Try its index instead."
            )
        return index
    raise TypeError(f"Unkown mode type {type(mode)}, it should be int or str")


def validate_inputs(
    mode: int | str, select: str | list[int | str] | None, size: int
) -> list[int]:
    """Return the sorted OSA indices that `mode` and `select` ask for.

    The list is empty when `select` selects no mode.

    Raises
    ------
    ValueError
        If a mode is invalid, a selected mode is above `mode`, or `select`
        holds a single mode other than `mode`.
    TypeError
        If `size` is not a nonnegative integer or a mode is neither an
        integer nor a string.
    """
    if type(size) is not int or size < 0:
        raise TypeError(
            f"size should be a nonnegative integer, not {size} of {type(size)}"
        )

    index = validate_mode(mode)

    mode_list = []
    if select is None:
        mode_list.append(index)
    elif type(select) is str:
        if select.lower() == "all":
            mode_list = list(range(index + 1))
    elif type(select) is list:
        if len(select) == 1:
            item = validate_mode(select[0])
            if item != index:
                raise ValueError(f"Please select mode={select[0]} instead")
        for selected in select:
            item = validate_mode(selected)
            if item > index:
                raise ValueError(f"selected mode {item} bigger than {index}")
            mode_list.append(item)
    return sorted(mode_list)


def create_pupil_mesh(n_pixels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the Cartesian coordinates of a square pupil grid spanning [-1, 1]."""
    x = torch.linspace(-1, 1, n_pixels)
    y = torch.linspace(-1, 1, n_pixels)
    kx, ky = torch.meshgrid(x, y, indexing="xy")
    return kx, ky


def create_zernike_aberrations(
    zernike_coefficients: torch.Tensor, n_pix_pupil: int, mesh_type: str
) -> torch.Tensor:
    """Return the complex64 pupil phase factor of a sum of Zernike polynomials.

    The phase is the sum of the first `len(zernike_coefficients)` polynomials
    in OSA order, each weighted by its coefficient in radians.

    Parameters
    ----------
    mesh_type
        Only `"cartesian"` is supported.

    Raises
    ------
    ValueError
        If `mesh_type` is not `"cartesian"`.
    """
    n_zernike = len(zernike_coefficients)
    if mesh_type != "cartesian":
        raise ValueError(f"Invalid mesh type {mesh_type}, choose 'cartesian'.")
    zernike_basis = zernike_polynomials(
        mode=n_zernike - 1, size=n_pix_pupil, select="all"
    )
    zernike_coefficients = zernike_coefficients.reshape(1, 1, n_zernike)
    zernike_phase = torch.sum(
        zernike_coefficients * torch.from_numpy(zernike_basis), dim=2
    )
    return torch.exp(1j * zernike_phase).to(torch.complex64)


def create_special_pupil(
    n_pix_pupil: int, name: str | None, tophat_radius: float = 0.5
) -> torch.Tensor:
    """Return the complex64 pupil of a phase mask outside the Zernike basis.

    Parameters
    ----------
    name
        `None` for a flat phase, `"vortex"` for a donut beam, `"halfmoon-h"`
        or `"halfmoon-v"` for a horizontal or vertical half-moon beam, or
        `"tophat"` for a phase step of pi outside `tophat_radius`.

    Raises
    ------
    ValueError
        If `name` is none of the above.
    """
    valid_names = [None, "vortex", "halfmoon-h", "halfmoon-v", "tophat"]
    kx, ky = create_pupil_mesh(n_pixels=n_pix_pupil)
    match name:
        case None:
            phase_mask = torch.zeros(n_pix_pupil, n_pix_pupil)
        case "vortex":
            phase_mask = torch.atan2(kx, ky)
        case "halfmoon-h":
            phase_mask = torch.zeros(n_pix_pupil, n_pix_pupil)
            phase_mask[0 : n_pix_pupil // 2, :] = torch.pi
        case "halfmoon-v":
            phase_mask = torch.zeros(n_pix_pupil, n_pix_pupil)
            phase_mask[:, 0 : n_pix_pupil // 2] = torch.pi
        case "tophat":
            inner_disk = kx**2 + ky**2 - tophat_radius**2
            phase_mask = torch.where(inner_disk > 0, torch.pi, 0)
        case _:
            raise ValueError(
                f"Invalid name for the special pupil {name}, "
                f"choose one of the following: {valid_names}"
            )
    return torch.exp(1j * phase_mask).to(torch.complex64)
