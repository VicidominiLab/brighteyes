# Origin: Biomedical-Imaging-Group/psf_generator, src/psf_generator/propagators/propagator.py, cartesian_propagator.py, vectorial_cartesian_propagator.py and src/psf_generator/utils/czt.py at 0.0.2.
# SPDX-License-Identifier: MIT
# Copyright (c) 2024 Biomedical Imaging Group, EPFL. See LICENSE-psf-generator.
"""Vectorial focus field of a lens, computed in Cartesian pupil coordinates."""

from __future__ import annotations

import math

import torch
from torch.fft import fft2, ifft2

from ._zernike import (
    create_pupil_mesh,
    create_special_pupil,
    create_zernike_aberrations,
)


class VectorialCartesianPropagator:
    """Propagate a polarized pupil field to the focus by the Richards-Wolf integral.

    The pupil is sampled on a Cartesian grid of direction sines, and the
    integral is evaluated with a chirp-z transform that zooms on the field of
    view. The pupil carries the `1 / s_z` factor of the Cartesian
    parameterization, the aplanatic apodization when asked, an optional
    Gaussian envelope, Zernike aberrations and a special phase mask.

    Parameters
    ----------
    n_pix_pupil, n_pix_psf
        Side of the square pupil and focal-plane grids, in pixels.
    zernike_coefficients
        Coefficients in radians of the first Zernike polynomials in OSA order.
    special_phase_mask
        Name of a phase mask that `create_special_pupil` accepts.
    e0x, e0y
        Components of the incident electric field.
    wavelength
        Wavelength in the immersion medium, in the length unit of `fov`.
    fov
        Side of the square field of view, sampled by `n_pix_psf` points from
        `-fov / 2` to `fov / 2`, both included.
    defocus_min, defocus_max, n_defocus
        Axial planes to compute, evenly spaced between the two limits.
    apod_factor
        Whether to apply the aplanatic apodization factor `sqrt(s_z)`.
    envelope
        Width of the Gaussian envelope `exp(-sin(theta)**2 / envelope**2)` on
        the pupil, or `None` for a flat pupil.
    n_i0
        Refractive index of the immersion medium.
    """

    def __init__(
        self,
        *,
        n_pix_pupil: int = 128,
        n_pix_psf: int = 128,
        device: torch.device | str = "cpu",
        zernike_coefficients: torch.Tensor | None = None,
        special_phase_mask: str | None = None,
        e0x: complex = 1.0,
        e0y: complex = 0.0,
        wavelength: float = 632,
        na: float = 1.3,
        fov: float = 1000,
        defocus_min: float = 0,
        defocus_max: float = 0,
        n_defocus: int = 1,
        apod_factor: bool = False,
        envelope: float | None = None,
        n_i0: float = 1.5,
    ) -> None:
        self.n_pix_pupil = n_pix_pupil
        self.n_pix_psf = n_pix_psf
        self.device = device
        if zernike_coefficients is None:
            zernike_coefficients = torch.tensor([0])
        self.zernike_coefficients = zernike_coefficients
        self.special_phase_mask = special_phase_mask
        self.e0x = e0x
        self.e0y = e0y

        k = 2 * torch.pi / wavelength
        self.s_max = torch.tensor(na / n_i0)
        self.zoom_factor = 2 * self.s_max * fov / wavelength / (n_pix_pupil - 1)

        self.s_x = torch.linspace(-1, 1, n_pix_pupil).to(device)
        self.ds = self.s_x[1] - self.s_x[0]
        s_xx, s_yy = torch.meshgrid(self.s_x, self.s_x, indexing="ij")
        s_zz = torch.sqrt(
            (1 - self.s_max**2 * (s_xx**2 + s_yy**2)).clamp(min=0.001)
        ).reshape(1, 1, n_pix_pupil, n_pix_pupil)

        self.correction_factor = (
            torch.ones(1, 1, n_pix_pupil, n_pix_pupil).to(torch.complex64).to(device)
        )
        self.correction_factor *= 1 / s_zz
        if apod_factor:
            self.correction_factor *= torch.sqrt(s_zz)
        if envelope is not None:
            self.correction_factor *= torch.exp(-(1 - s_zz**2) / envelope**2)

        defocus_range = (
            torch.linspace(defocus_min, defocus_max, n_defocus)
            .reshape(-1, 1, 1, 1)
            .to(device)
        )
        self.defocus_filters = torch.exp(1j * k * s_zz * defocus_range)

    def get_input_field(self) -> torch.Tensor:
        """Return the far field of the incident field on the pupil, per component."""
        sin_xx, sin_yy = torch.meshgrid(
            self.s_x * self.s_max, self.s_x * self.s_max, indexing="ij"
        )
        sin_t_sq = sin_xx**2 + sin_yy**2
        s_valid = sin_t_sq <= self.s_max**2
        sin_theta = torch.sqrt(sin_t_sq)
        cos_theta = torch.sqrt(1.0 - sin_t_sq)
        phi = torch.atan2(sin_yy, sin_xx)
        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        sin_2phi = 2.0 * sin_phi * cos_phi
        cos_2phi = cos_phi**2 - sin_phi**2

        kx, ky = create_pupil_mesh(n_pixels=self.n_pix_pupil)
        single_field = (kx**2 + ky**2 <= 1).to(torch.complex64)
        input_field = torch.stack(
            (self.e0x * single_field, self.e0y * single_field), dim=0
        ).to(self.device)

        field_x, field_y = input_field[0, :, :], input_field[1, :, :]
        e_inf_x = ((cos_theta + 1.0) + (cos_theta - 1.0) * cos_2phi) * field_x + (
            cos_theta - 1.0
        ) * sin_2phi * field_y
        e_inf_y = ((cos_theta + 1.0) - (cos_theta - 1.0) * cos_2phi) * field_y + (
            cos_theta - 1.0
        ) * sin_2phi * field_x
        e_inf_z = -2.0 * sin_theta * (cos_phi * field_x + sin_phi * field_y)

        e_infs = [
            torch.where(s_valid, e_inf, 0.0) / 2
            for e_inf in (e_inf_x, e_inf_y, e_inf_z)
        ]
        return torch.stack(e_infs, dim=0)

    def get_pupil(self) -> torch.Tensor:
        """Return the pupil function: the input field times every pupil factor."""
        zernike_aberrations = create_zernike_aberrations(
            self.zernike_coefficients, self.n_pix_pupil, mesh_type="cartesian"
        ).to(self.device)
        special_aberrations = create_special_pupil(
            self.n_pix_pupil, name=self.special_phase_mask
        ).to(self.device)
        aberrations = zernike_aberrations * special_aberrations * self.correction_factor
        return self.get_input_field() * aberrations

    def compute_focus_field(self) -> torch.Tensor:
        """Return the electric field at the focus.

        The field has shape `(n_defocus, 3, n_pix_psf, n_pix_psf)`, with the
        x, y and z components along the second axis.
        """
        field = (
            custom_ifft2(
                self.get_pupil() * self.defocus_filters,
                self.n_pix_psf,
                k_start=-self.zoom_factor * torch.pi,
                k_end=self.zoom_factor * torch.pi,
            )
            * (self.ds * self.s_max) ** 2
        )
        return field / (2 * math.pi)


def custom_ifft2(
    x: torch.Tensor, size: int, k_start: torch.Tensor, k_end: torch.Tensor
) -> torch.Tensor:
    """Return the inverse 2D DFT of `x` sampled between two frequencies.

    The last two axes of `x` are a square image whose centre is the origin.
    The result samples its inverse transform, without normalization, on a
    `size` by `size` grid whose angular frequencies run from `k_start` to
    `k_end`, both included.
    """
    n = x.shape[-2]
    w_phase = (k_end - k_start) / (size - 1)
    k = torch.arange(size)
    kx, ky = torch.meshgrid(k, k, indexing="ij")
    center_correction = torch.exp(
        1j * (n - 1) / 2 * (2 * k_start - w_phase * (kx + ky))
    ).to(x.device)
    result = czt2d(x, size, w_phase, -k_start) * center_correction
    result *= torch.exp(1j * (2 * (n - 1) * k_end))
    return result


def czt2d(
    x: torch.Tensor, size: int, w_phase: torch.Tensor, a_phase: torch.Tensor
) -> torch.Tensor:
    """Return the 2D chirp-z transform of the last two axes of `x`.

    Parameters
    ----------
    size
        Side of the square output.
    w_phase, a_phase
        Phase step between output samples and phase of the first one.
    """
    n = x.shape[-2]
    max_dim = max(n, size)
    fft_dim = int(2 ** torch.ceil(torch.log2(torch.tensor(n + size - 1))))
    device = x.device

    k = torch.arange(max_dim).to(device)
    kx, ky = torch.meshgrid(k, k, indexing="ij")

    wk2 = torch.exp(1j * w_phase * (kx**2 + ky**2) / 2).to(device)
    aw_factor = (
        torch.exp(-1j * a_phase * (kx[:n, :n] + ky[:n, :n])).to(device) * wk2[:n, :n]
    )
    second_factor = fft2(
        1
        / torch.hstack(
            (
                torch.vstack(
                    (
                        torch.flip(wk2[1:n, 1:n], dims=(0, 1)),
                        torch.flip(wk2[:size, 1:n], dims=(1,)),
                    ),
                ),
                torch.vstack(
                    (torch.flip(wk2[1:n, :size], dims=(0,)), wk2[:size, :size]),
                ),
            ),
        ),
        s=(fft_dim, fft_dim),
    )
    idx = slice(n - 1, n + size - 1)

    output: torch.Tensor = ifft2(
        fft2(x * aw_factor, s=(fft_dim, fft_dim)) * second_factor
    )
    return wk2[:size, :size] * output[..., idx, idx]
