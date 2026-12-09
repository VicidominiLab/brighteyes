# Origin: VicidominiLab/BrightEyes-ISM, src/brighteyes_ism/simulation/PSF_sim.py at d799720.
"""Point-spread function simulation parameters and algorithms."""

from __future__ import annotations

import copy as cp
from dataclasses import dataclass, fields
from numbers import Number
from typing import TYPE_CHECKING, Literal, cast, overload

import numpy as np
import torch
from numpy.typing import NDArray

from ...common import partial_convolution, select_device
from ._detector import PinholeShape, detector_mask
from ._propagator import VectorialCartesianPropagator
from ._zernike import ZERNIKE_NAMES, create_special_pupil, create_zernike_aberrations

if TYPE_CHECKING:
    from collections.abc import Sequence

Array = NDArray[np.float64]

# %% functions


@dataclass(kw_only=True)
class GridParameters:
    """The sampling of a simulation and the geometry of its detector.

    Lengths in the sample are in nanometres, and lengths on the detector in
    nanometres of the detector itself, before the magnification.

    Attributes
    ----------
    pixel_size
        The lateral size of a pixel of the images.
    plane_spacing
        The distance between two axial planes.
    pixel_count
        The number of pixels along each lateral axis.
    plane_count
        The number of axial planes.
    detector_pitch
        The distance between the centres of two detector pixels.
    detector_pixel_size
        The size of one detector pixel.
    pinhole_shape
        The shape of each detector pixel.
    geometry
        The arrangement of the detector pixels, `"rect"` or `"hex"`.
    detector_size
        The number of detector pixels along each side, or a pair for a
        rectangular detector.
    magnification
        The magnification from the sample to the detector.
    rotation
        The rotation of the detector, in radians.
    mirroring
        1, or -1 when the detector is mirrored along its first axis.
    name
        `"airyscan"` for the Airyscan detector, otherwise None.
    """

    pixel_size: float = 40
    plane_spacing: float = 50
    pixel_count: int = 100
    plane_count: int = 1
    detector_pitch: float = 75e3
    detector_pixel_size: float = 50e3
    pinhole_shape: PinholeShape = "square"
    geometry: str = "rect"
    detector_size: int | tuple[int, int] = 5
    magnification: float = 450
    rotation: float = 0
    mirroring: int = 1
    name: str | None = None

    @property
    def field_of_view(self) -> float:
        """The lateral size of the images."""
        return self.pixel_count * self.pixel_size

    @property
    def axial_range(self) -> float:
        """The axial extent of the planes."""
        return self.plane_count * self.plane_spacing

    @property
    def channel_count(self) -> int | float:
        """The number of detector channels."""
        Ntot: int | float
        if np.ndim(self.detector_size) == 0:
            n_sides = cast("int", self.detector_size)
            if self.geometry == "rect":
                Ntot = n_sides**2
            elif self.geometry == "hex":
                Ntot = cast(
                    "float",
                    n_sides**2 - n_sides // 2 - (1 + (-1) ** ((n_sides + 1) / 2)) * 0.5,
                )
            else:
                raise ValueError("Detector geometry not valid. Select 'rect' or 'hex'.")
        elif np.ndim(self.detector_size) == 1:
            sizes = cast("tuple[int, int]", self.detector_size)
            Ntot = sizes[1] * sizes[0]
        else:
            raise ValueError("N has to a be a single or a couple of positive integers.")
        return Ntot

    def spad_size(
        self, mode: str = "magnified", simPar: SimulationSettings | None = None
    ) -> float | None:
        """Return the detector size in the selected coordinate space."""
        size = (
            self.detector_pitch * (cast("int", self.detector_size) - 1)
            + self.detector_pixel_size
        )
        if simPar is not None:
            return size / self.magnification / simPar.airy_unit
        elif mode == "magnified":
            return size / self.magnification
        elif mode == "real":
            return size
        return None

    def copy(self) -> GridParameters:
        """Return a shallow copy of the grid parameters."""
        return cp.copy(self)

    def __str__(self) -> str:
        """Return one line per field, its name padded and its numbers at two decimals."""
        return "\n".join(
            f"{field.name:<14} {value:.2f}"
            if isinstance(value := getattr(self, field.name), Number)
            else f"{field.name:<14} {value}"
            for field in fields(self)
        )


@dataclass(kw_only=True)
class SimulationSettings:
    """The optical settings of one beam of a PSF simulation.

    Attributes
    ----------
    na
        The numerical aperture of the objective.
    refractive_index
        The refractive index of the sample.
    wavelength
        The wavelength, in nanometres.
    aperture_radius
        The radius of the aperture of the objective, in millimetres.
    beam_radius
        The radius at which the amplitude of an incident Gaussian beam falls
        to 1/e on the aperture of the objective, in millimetres. It is read
        when `field` is `"Gaussian"`.
    polarization_amplitude
        The angle, in degrees, whose cosine and sine weigh the two components
        of the polarization.
    polarization_phase
        The phase between the two components of the polarization, in degrees.
    intensity
        The intensity of the field at the pupil.
    field
        `"PlaneWave"` for a flat field at the pupil, or `"Gaussian"` for a
        Gaussian beam of radius `beam_radius`.
    mask
        The name of a phase mask at the pupil, such as `"vortex"`, or None.
    mask_sampling
        The number of samples across the pupil.
    sted_saturation
        The largest saturation factor of the STED beam.
    sted_pulse_width
        The duration of the STED pulse, in nanoseconds.
    sted_lifetime
        The fluorescence lifetime, in nanoseconds.
    aberration_indices
        The indices of the Zernike aberrations, or None.
    aberration_amplitudes
        The amplitude of each aberration, in radians.
    """

    na: float = 1.4
    refractive_index: float = 1.5
    wavelength: float = 485.0
    aperture_radius: float = 2.8
    beam_radius: float = 100.0
    polarization_amplitude: float = 45.0
    polarization_phase: float = 90.0
    intensity: float = 1
    field: str = "PlaneWave"
    mask: str | None = None
    mask_sampling: int = 200
    sted_saturation: float = 50
    sted_pulse_width: float = 1
    sted_lifetime: float = 3.5
    aberration_indices: int | Sequence[int] | None = None
    aberration_amplitudes: float | Sequence[float] | Array | None = None

    @property
    def focal_length(self) -> float:
        """The focal length of the objective, in millimetres."""
        return self.aperture_radius * self.refractive_index / self.na

    @property
    def aperture_angle(self) -> float:
        """The half angle of the aperture of the objective, in radians."""
        return cast("float", np.arcsin(self.na / self.refractive_index))

    @property
    def airy_unit(self) -> float:
        """The Airy unit."""
        au = 1.22 * self.wavelength / self.na
        return au

    @property
    def depth_of_field(self) -> float:
        """The depth of field."""
        dof = 2 * self.refractive_index * self.wavelength / (self.na**2)
        return dof

    @property
    def aberration(self) -> str | list[str]:
        """The names of the Zernike aberrations, or `"None"`."""
        if self.aberration_indices is None:
            return "None"

        zernike_index: Sequence[int]
        if np.isscalar(self.aberration_indices):
            zernike_index = [cast("int", self.aberration_indices)]
        else:
            zernike_index = cast("Sequence[int]", self.aberration_indices)

        names = []
        for name, index in ZERNIKE_NAMES.items():
            if index in zernike_index:
                names.append(name)

        return names

    @property
    def wavefront(self) -> Array:
        """The phase of the pupil, NaN outside it."""
        if self.aberration_indices is not None:
            zernike = torch.zeros(np.max(self.aberration_indices) + 1)
            zernike[self.aberration_indices] = torch.as_tensor(
                self.aberration_amplitudes
            ).float()
        else:
            zernike = torch.zeros(1)

        zer_wf = create_zernike_aberrations(zernike, self.mask_sampling, "cartesian")

        mask_wf: torch.Tensor | int
        if self.mask is not None:
            mask_wf = create_special_pupil(self.mask_sampling, self.mask)
        else:
            mask_wf = 1

        wf = torch.angle(zer_wf * mask_wf).cpu().detach().numpy()

        x = np.linspace(-1, 1, num=self.mask_sampling)
        xx, yy = np.meshgrid(x, x)
        r = np.sqrt(xx**2 + yy**2)
        pupil = np.where(r < 1, 1, np.nan)

        return wf * pupil

    def copy(self) -> SimulationSettings:
        """Return a shallow copy of the optical settings."""
        return cp.copy(self)

    def __str__(self) -> str:
        """Return one line per field, its name padded to 14 characters."""
        return "\n".join(
            f"{field.name:<14} {getattr(self, field.name)}" for field in fields(self)
        )


def simulate_psf(
    par: SimulationSettings,
    pxsizex: float,
    Nx: int,
    rangez: Sequence[float],
    nz: int,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Simulate an excitation point-spread function and its electric field."""
    kwargs = {
        "apod_factor": True,
        "defocus_min": rangez[0],
        "defocus_max": rangez[1],
        "n_defocus": nz,
        "n_pix_psf": Nx,
        "fov": Nx * pxsizex,
        "n_pix_pupil": par.mask_sampling,
        "na": par.na,
        "n_i0": par.refractive_index,
        "wavelength": par.wavelength / par.refractive_index,
        "e0x": np.cos(np.deg2rad(par.polarization_amplitude)),
        "e0y": np.sin(np.deg2rad(par.polarization_amplitude))
        * np.exp(1j * np.deg2rad(par.polarization_phase)),
    }

    # Amplitude envelope

    if par.field == "Gaussian":
        # the envelope is a width in the sine of the ray angle, and a ray at
        # that angle crosses the aperture at the focal length times the sine
        kwargs.update({"envelope": par.beam_radius / par.focal_length})

    # Phase Mask

    if par.mask is not None:
        kwargs.update({"special_phase_mask": par.mask})

    if par.aberration_indices is not None:
        zernike = torch.zeros(np.max(par.aberration_indices) + 1)
        zernike[par.aberration_indices] = torch.as_tensor(
            par.aberration_amplitudes
        ).float()
        kwargs.update({"zernike_coefficients": zernike})

    propagator = VectorialCartesianPropagator(**kwargs, device=device)

    fields = propagator.compute_focus_field()

    psf = torch.sum(torch.abs(fields) ** 2, 1)

    psf = psf * par.intensity / torch.sum(psf)

    return psf, fields


@overload
def simulate_spad_psf(
    gridPar: GridParameters,
    exPar: SimulationSettings,
    emPar: SimulationSettings,
    stedPar: SimulationSettings | None = None,
    spad: torch.Tensor | Array | None = None,
    n_photon_excitation: int = 1,
    stack: str | Sequence[float] = "symmetrical",
    normalize: bool = True,
    device: str | torch.device = "auto",
    output: Literal["numpy"] = "numpy",
    *,
    plane: float | None = None,
) -> tuple[Array, Array, Array]: ...


@overload
def simulate_spad_psf(
    gridPar: GridParameters,
    exPar: SimulationSettings,
    emPar: SimulationSettings,
    stedPar: SimulationSettings | None = None,
    spad: torch.Tensor | Array | None = None,
    n_photon_excitation: int = 1,
    stack: str | Sequence[float] = "symmetrical",
    normalize: bool = True,
    device: str | torch.device = "auto",
    *,
    output: Literal["tensor"],
    plane: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]: ...


def simulate_spad_psf(
    gridPar: GridParameters,
    exPar: SimulationSettings,
    emPar: SimulationSettings,
    stedPar: SimulationSettings | None = None,
    spad: torch.Tensor | Array | None = None,
    n_photon_excitation: int = 1,
    stack: str | Sequence[float] = "symmetrical",
    normalize: bool = True,
    device: str | torch.device = "auto",
    output: str = "numpy",
    *,
    plane: float | None = None,
) -> tuple[Array | torch.Tensor, Array | torch.Tensor, Array | torch.Tensor]:
    """Simulate the PSF of each detector channel, its detection and excitation PSFs.

    Without `plane`, the PSFs are simulated over the `gridPar.plane_count` planes that
    `stack` places: `"symmetrical"` around the focus, `"positive"` or
    `"negative"` from it, or at the depths it lists. Normalising divides every
    plane by the flux of the focal plane. With `plane`, the PSFs are simulated
    in that one plane and returned without the plane axis, each normalised to
    a total of 1. STED settings deplete the excitation with a vortex donut.

    Parameters
    ----------
    device
        Where the simulation runs, as
        [`select_device`][brighteyes.common.select_device] reads it.
    output
        `"numpy"` for arrays or `"tensor"` for torch tensors.
    """
    if plane is not None:
        grid = gridPar.copy()
        grid.plane_count = 1
        psf_2d, detection_2d, excitation_2d = simulate_spad_psf(
            grid,
            exPar,
            emPar,
            stedPar,
            spad,
            n_photon_excitation,
            [plane, plane],
            False,
            device,
            # the overloads take a literal, and the caller's choice passes through
            cast("Literal['numpy']", output),
        )

        psf_2d = np.squeeze(psf_2d)
        detection_2d = np.squeeze(detection_2d)
        excitation_2d = np.squeeze(excitation_2d)

        if normalize is True:
            psf_2d = psf_2d / psf_2d.sum()
            detection_2d = detection_2d / detection_2d.sum()
            excitation_2d = excitation_2d / excitation_2d.sum()

        return psf_2d, detection_2d, excitation_2d

    device = select_device(device)

    zeta: Sequence[float] | Array
    if stack == "symmetrical":
        zeta = cast(
            "Array",
            (np.arange(gridPar.plane_count) - gridPar.plane_count // 2)
            * gridPar.plane_spacing,
        )
    elif stack == "positive":
        zeta = cast("Array", np.arange(gridPar.plane_count) * gridPar.plane_spacing)
    elif stack == "negative":
        zeta = cast("Array", -np.arange(gridPar.plane_count) * gridPar.plane_spacing)
    else:
        zeta = cast("Sequence[float] | Array", stack)

    # simulate detector array

    pinholes: torch.Tensor
    if spad is None:
        pinholes = detector_mask(gridPar, device)
    else:
        pinholes = cast("torch.Tensor", spad)

    # Simulate ism psfs

    depths = [zeta[0], zeta[-1]]
    exPSF, _ = simulate_psf(
        exPar,
        gridPar.pixel_size,
        gridPar.pixel_count,
        depths,
        gridPar.plane_count,
        device,
    )
    emPSF, _ = simulate_psf(
        emPar,
        gridPar.pixel_size,
        gridPar.pixel_count,
        depths,
        gridPar.plane_count,
        device,
    )

    detPSF = partial_convolution(emPSF, pinholes, "zxy", "xyc", "xy")

    # Apply non-linearity to excitation

    if n_photon_excitation > 1:
        exPSF = exPSF**n_photon_excitation

    # Simulate donut

    if stedPar is not None:
        vortex = stedPar.copy()
        vortex.mask = "vortex"
        donut, _ = simulate_psf(
            vortex,
            gridPar.pixel_size,
            gridPar.pixel_count,
            depths,
            gridPar.plane_count,
            device,
        )
        donut = donut * stedPar.sted_saturation / torch.max(donut)
        exPSF = exPSF * torch.exp(
            -donut * stedPar.sted_pulse_width / stedPar.sted_lifetime
        )

    # Calculate total PSF

    PSF = torch.einsum("zxyc, zxy -> zxyc", detPSF, exPSF)

    if normalize is True:
        idx = np.argwhere(zeta == 0).item()
        focal_flux = PSF[idx].sum()
        for i, z in enumerate(zeta):
            PSF[i] = PSF[i] / focal_flux

    if output == "numpy":
        return (
            PSF.cpu().detach().numpy(),
            detPSF.cpu().detach().numpy(),
            exPSF.cpu().detach().numpy(),
        )
    elif output == "tensor":
        return PSF, detPSF, exPSF
    else:
        raise Exception("Output unknown")  # noqa: TRY002
