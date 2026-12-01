# Origin: VicidominiLab/s2ISM, src/s2ism/psf_estimator.py at 10bb5fc.
"""Estimate point-spread functions from imaging measurements."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from scipy.signal import argrelmax, argrelmin
from scipy.special import kl_div as kl
from scipy.stats import pearsonr as pearson

from ... import common
from ._magnification import estimate_magnification
from ._misalignment import center_psf, estimate_misalignment
from ._psf import GridParameters, SimulationSettings, simulate_spad_psf
from ._shift_vectors import _detector_geometry

if TYPE_CHECKING:
    from .._types import Array


@dataclass(frozen=True)
class GridEstimate:
    """The detector geometry that `estimate_grid` found.

    Attributes
    ----------
    grid
        A copy of the grid passed in, with the rotation, the mirroring and the
        magnification that match the data.
    shift
        The shift between two neighbouring detector channels in the sample,
        in the units of `pixel_size`.
    """

    grid: GridParameters
    shift: float


def estimate_grid(
    dset: Array,
    grid: GridParameters,
    excitation_wavelength: float,
    emission_wavelength: float,
    na: float,
) -> GridEstimate:
    """Estimate the rotation, the mirroring and the magnification of a detector.

    The shifts between the channels of the ISM dataset `dset`, whose last axis
    holds the channels, give the rotation and the mirroring of the detector
    that `grid` describes, and the size of the shift gives the magnification.
    The grid passed in is left unchanged.
    """
    estimated = grid.copy()
    par = _detector_geometry(dset, grid.geometry, grid.name)
    shift_value = par[0] * grid.pixel_size
    estimated.rotation = par[1]  # rad
    estimated.mirroring = par[2]  # +/- 1
    estimated.magnification = np.round(
        estimate_magnification(
            shift_value,
            wl_ex=excitation_wavelength,
            wl_em=emission_wavelength,
            pxpitch=grid.detector_pitch,
            pxdim=grid.detector_pixel_size,
            na=na,
        )
    )
    return GridEstimate(estimated, shift_value)


def estimate_psf_width(
    pxsizex: float,
    pxsizez: float,
    Nz: int,
    simPar: SimulationSettings,
    spad_size: float,
    stack: str = "positive",
) -> int:
    """Estimate the field width needed to contain a point-spread function."""
    if stack == "positive" or stack == "negative":
        z = pxsizez * Nz
    else:
        z = pxsizez * (Nz // 2)

    M2 = 3

    w0 = simPar.airy_unit / 2

    z_r = (np.pi * w0**2 * simPar.refractive_index) / simPar.wavelength
    w_z = w0 * np.sqrt(1 + (M2 * z / z_r) ** 2)

    Nx = int(np.round(2 * (w_z + spad_size) / pxsizex))

    if Nx % 2 == 0:
        Nx += 1

    return Nx


def estimate_psf_from_data(
    data: Array,
    exPar: SimulationSettings,
    emPar: SimulationSettings,
    grid: GridParameters,
    downsample: bool = True,
    stedPar: SimulationSettings | None = None,
    z_out_of_focus: str | float = "ToFind",
    n_photon_excitation: int = 1,
    stack: str = "symmetrical",
    check_alignment: bool = False,
) -> tuple[Array, Array, Array]:
    """Generate point-spread functions from an imaging dataset."""
    N = int(np.sqrt(data.shape[-1]))

    # if the depth of the background plane is not set, those lines calculates it by minimizing the correlation between
    # focal PSF and the PSFs along the z-axis.
    if isinstance(z_out_of_focus, str) and z_out_of_focus == "ToFind":
        # generating a stack of PSFs along the z-axis and calculating the correlation curve to minimize
        pxsizez, _, _ = find_out_of_focus_plane(
            grid.pixel_size, exPar, emPar, mode="KL", stack="positive"
        )
    else:
        pxsizez = float(z_out_of_focus)

    # find rotation, mirroring, and magnification parameters from the data
    grid_simul = estimate_grid(
        data, grid, exPar.wavelength, emPar.wavelength, emPar.na
    ).grid

    print(grid_simul)

    if downsample is True:
        ups = int(
            choose_upsampling(
                grid_simul.pixel_size, pxsize_sim=int(emPar.airy_unit / 100)
            )
        )
    else:
        ups = 1

    # calculate optimal simulation range
    Nx_simul = estimate_psf_width(
        grid_simul.pixel_size,
        grid_simul.plane_spacing,
        grid_simul.plane_count,
        exPar,
        cast("float", grid_simul.spad_size()),
        stack=stack,
    )

    # calculate upsampled pixel size and number of pixels to have a more precise simulation of the PSFs
    pxsize_simul = grid_simul.pixel_size / ups
    Nx_up = Nx_simul * ups

    grid_simul.pixel_count = Nx_up
    grid_simul.pixel_size = pxsize_simul
    grid_simul.plane_spacing = pxsizez
    grid_simul.detector_size = N

    if check_alignment is True:
        tip, tilt = estimate_misalignment(
            data, grid.detector_pitch, grid.magnification, exPar.na, exPar.wavelength
        )
        exPar.aberration_indices = [1, 2]
        exPar.aberration_amplitudes = [tip, tilt]

    Psf, detPsf, exPsf = simulate_spad_psf(
        grid_simul,
        exPar,
        emPar,
        n_photon_excitation=n_photon_excitation,
        stedPar=stedPar,
        spad=None,
        stack=stack,
    )

    if check_alignment is True:
        Psf = center_psf(Psf)

    # downsampling the PSFs to the original pixel size
    if downsample:
        Psf_ds = common.downsample(Psf, ups, order="zxyc")
        detPsf_ds = common.downsample(detPsf, ups, order="zxyc")
        exPsf_ds = common.downsample(exPsf, ups, order="zxy")
    else:
        Psf_ds = Psf
        detPsf_ds = detPsf
        exPsf_ds = exPsf

    return Psf_ds, detPsf_ds, exPsf_ds


def choose_upsampling(pxsize_exp: float, pxsize_sim: float = 4) -> np.int64:
    """Choose an upsampling factor for point-spread function simulation."""
    # generating an array containing a set of valid values as up sampling factors
    ups = np.arange(1, np.floor(pxsize_exp)).astype(int)

    l = len(ups)

    res = np.empty(l)

    for i in range(l):
        res[i] = (
            pxsize_exp / ups[i] - pxsize_sim
        ) ** 2  # norm function to find the upsampling value that minimizes
        # the difference between the experimental and simulated pixel size (passed as default in this function)

    index = np.argmin(res)

    ups_opt = ups[index]  # optimal upsampling value retrieved

    return cast("np.int64", ups_opt)


def find_out_of_focus_plane(
    pxsizex: float | None = None,
    exPar: SimulationSettings | None = None,
    emPar: SimulationSettings | None = None,
    grid: GridParameters | None = None,
    stedPar: SimulationSettings | None = None,
    mode: str = "Pearson",
    stack: str = "symmetrical",
    input_psf: list[Array] | None = None,
) -> tuple[float, list[Array], Array]:
    """Find the plane of a PSF stack that differs most from its first plane.

    With `input_psf`, the PSF, detection PSF and excitation PSF stacks it holds
    are compared on the planes of `grid`. Otherwise the stacks are simulated
    from `exPar` and `emPar` on the planes of `grid`, or, without a grid, on
    60 planes spaced by a fortieth of the depth of field, with pixels of
    `pxsizex`.

    The depth of the plane comes first, then the three stacks, then the KL
    divergence or the Pearson correlation of each plane of the PSF with its
    first plane, as `mode` says.
    [`plot_out_of_focus_curve`][brighteyes.plotting.plot_out_of_focus_curve]
    draws that curve.
    """
    if input_psf is not None:
        if grid is None:
            raise Exception("Grid parameters are needed with an input PSF.")  # noqa: TRY002
        correlation, PSF = compare_psf_planes(
            gridPar=grid, input_psf=input_psf, mode=mode
        )
        optimal_depth = find_max_discrepancy_plane(
            correlation=correlation, gridpar=grid, mode=mode
        )
        return optimal_depth, PSF, correlation

    if exPar is None:
        raise Exception("PSF parameters are needed.")  # noqa: TRY002

    if emPar is None:
        raise Exception("PSF parameters are needed.")  # noqa: TRY002

    if pxsizex is None and grid is None:
        raise Exception("Pixel size is needed as input.")  # noqa: TRY002

    if grid is None:
        range_z = 1.5 * exPar.depth_of_field
        nz = 60

        gridPar = GridParameters()
        gridPar.plane_count = nz
        gridPar.plane_spacing = np.round(range_z / nz)
        gridPar.pixel_size = cast("float", pxsizex)
    else:
        gridPar = grid.copy()

    # function calculating the correlation curve with Pearson correlation or Kullback-Leibler divergence
    correlation, PSF = compare_psf_planes(
        gridPar=gridPar,
        emPar=emPar,
        exPar=exPar,
        stedPar=stedPar,
        mode=mode,
        stack=stack,
    )

    optimal_depth = find_max_discrepancy_plane(
        correlation=correlation, gridpar=gridPar, mode=mode
    )

    return optimal_depth, PSF, correlation


def find_max_discrepancy_plane(
    correlation: Array, gridpar: GridParameters, mode: str
) -> float:
    """Find the axial plane with the greatest discrepancy."""
    if mode == "KL":
        idx = np.asarray(argrelmax(correlation)).ravel()[
            0
        ]  # find maximum of the KL divergence curve
    elif mode == "Pearson":
        idx = np.asarray(argrelmin(correlation)).ravel()[
            0
        ]  # find the minimum of the Pearson correlation curve
    else:
        raise Exception("Discrepancy method unknown.")  # noqa: TRY002

    optimal_depth = cast("np.float64", idx * gridpar.plane_spacing)

    return optimal_depth


def compare_psf_planes(
    gridPar: GridParameters,
    exPar: SimulationSettings | None = None,
    emPar: SimulationSettings | None = None,
    stedPar: SimulationSettings | None = None,
    mode: str = "Pearson",
    stack: str = "positive",
    input_psf: tuple[Array, Array, Array] | list[Array] | None = None,
) -> tuple[Array, list[Array]]:
    """Calculate divergence or correlation across a PSF stack."""
    if input_psf is None:
        if exPar is None or emPar is None:
            raise Exception("PSF is not an input. PSF parameters are needed.")  # noqa: TRY002

        gridPar.pixel_count = estimate_psf_width(
            gridPar.pixel_size,
            gridPar.plane_spacing,
            gridPar.plane_count,
            exPar,
            cast("float", gridPar.spad_size()),
        )
        # finding the minimum number of pixels needed to have the simulated PSFs contained in the FOV
        # (in order to minimize the time complexity of the simulation process)

        # Simulating PSFs stack
        PSF, detPSF, exPSF = simulate_spad_psf(
            gridPar, exPar, emPar, stedPar=stedPar, spad=None, stack=stack
        )

        # calculating crop value taking into account that PSFs inherently contain a shift as we move apart from the
        # central pixel of the detector array

        npx = int(
            np.round(
                (
                    (cast("int", gridPar.detector_size) // 2) * gridPar.detector_pitch
                    + gridPar.detector_pixel_size / 2
                )
                / gridPar.magnification
                / gridPar.pixel_size
            )
        )

        PSF = common.crop_edges(PSF, npx, edges="l,r,u,d", order="zxyc")
        detPSF = common.crop_edges(detPSF, npx, edges="l,r,u,d", order="zxyc")
        exPSF = common.crop_edges(exPSF, npx, edges="l,r,u,d", order="zxy")
    else:
        PSF, detPSF, exPSF = input_psf

    # Normalizing PSF of each axial plane with respect to the total flux of each axial plane
    for i in range(gridPar.plane_count):
        PSF[i] /= np.sum(PSF[i])

    corr = np.empty(gridPar.plane_count)
    # calculating the correlation/divergence between the in-focus PSF and the PSFs at different planes
    if mode == "KL":
        for i in range(gridPar.plane_count):
            corr[i] = kl(PSF[0, ...].flatten(), PSF[i, ...].flatten()).sum()

    elif mode == "Pearson":
        for i in range(gridPar.plane_count):
            corr[i] = pearson(PSF[0, ...].flatten(), PSF[i, ...].flatten())[0]

    return corr, [PSF, detPSF, exPSF]


def combine_psf_irf(psf: Array, irf: Array) -> Array:
    """Combine spatial point-spread functions with temporal responses."""
    shape_in = psf.shape
    nbin = irf.shape[0]
    shape_out = shape_in + (nbin,)

    psf_rep = np.repeat(psf, nbin).reshape(shape_out)
    psf_rep = np.swapaxes(psf_rep, -2, -1)

    psf_irf = np.einsum("...lm , lm -> ...lm", psf_rep, irf)

    return cast("np.ndarray", psf_irf)
