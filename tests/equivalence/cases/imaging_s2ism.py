"""Equivalence cases for `s2ism`."""

import tempfile
from collections.abc import Callable
from dataclasses import fields
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import h5py
import numpy as np
import torch
from torch.fft import rfftn

from brighteyes.imaging.psf import GridParameters

from .._capture import printed as _printed
from .._inputs import (
    ism_dataset,
    ism_psf,
    mcs_h5_file,
    mcs_legacy_h5_file,
    shifted_spot_dataset,
)
from .._registry import Case, Legacy

S2ISM = "s2ism.s2ism"
ESTIMATOR = "s2ism.psf_estimator"
MAG = "s2ism.mag_finder"
MISALIGNMENT = "s2ism.misalignment"
SHIFTS = "s2ism.shift_vectors_minimizer"
DATAIO = "s2ism.dataio"
PSF_SIM = "brighteyes_ism.simulation.PSF_sim"
DETECTOR = "brighteyes_ism.simulation.detector"

# the names of the fields of the grid, and of the shift the old estimation kept
_GRID_TABLE = {
    "pxsizex",
    "pxsizez",
    "Nx",
    "Nz",
    "pxpitch",
    "pxdim",
    "N",
    "M",
    "shift",
} | {field.name for field in fields(GridParameters)}


def _module(obj: Any, old: str) -> Any:
    """Return the old module `old` for an old object, or its moved names."""
    return import_module(old) if obj.__module__.startswith("s2ism.") else Legacy(old)


def _sim(obj: Any) -> Any:
    # the old estimator module simulates with this module, imported as `sim`
    return _module(obj, PSF_SIM)


def _settings(sim: ModuleType, **changes: Any) -> Any:
    return sim.simSettings(mask_sampl=32, **changes)


def _grid(sim: ModuleType, **changes: Any) -> Any:
    return sim.GridParameters(**{"Nx": 41, "Nz": 2, "N": 3, "pxsizex": 60, **changes})


def _theory_shifts(f: Any, geometry: str, transform: Any) -> Any:
    module = _module(f, SHIFTS)
    coordinates = -np.swapaxes(_module(f, DETECTOR).det_coords(5, geometry), 0, 1)
    return module.transform_shift_vectors(
        transform, coordinates
    ) + np.random.default_rng(0).normal(0, 0.02, coordinates.shape)


def _scalar_psf_inputs() -> tuple[np.ndarray, float, float]:
    return np.linspace(-500.0, 500.0, 101), 640.0, 1.4


def _detector_psf(module: ModuleType) -> Any:
    r, wl, na = _scalar_psf_inputs()
    return module.scalar_psf_det(r, wl, na, 50e3, 75e3, 450.0)


def _minimizer_inputs(
    module: ModuleType, tolerance: float = 1e-6, **options: Any
) -> tuple[Any, str]:
    return _printed(
        lambda: module.loss_minimizer(
            60.0, 640.0, 660.0, 75e3, 50e3, 1.4, 500, tolerance, options
        )
    )


def _shift_loss_minimizer(
    module: ModuleType, mirror: int, **options: Any
) -> tuple[Any, str]:
    shift_theory = module.shift_matrix()
    shift_experiment = module.transform_shift_vectors([2.5, 0.4, mirror], shift_theory)
    return _printed(
        lambda: module.loss_minimizer(
            shift_experiment, shift_theory, 2, 0.5, 1e-6, options, mirror
        )
    )


def _crop_shift(module: ModuleType, geometry: str) -> Any:
    count = {"rect": 25, "hex": 23}[geometry]
    rng = np.random.default_rng(0)
    return module.crop_shift(rng.uniform(-1, 1, (count, 2)), geometry)


def _find_parameters(f: Any, geometry: str, transform: Any) -> Any:
    shifts = _theory_shifts(f, geometry, transform)
    return f(shifts, geometry)


def _fingerprint(dataset: np.ndarray) -> np.ndarray:
    # ndarray.sum with an axis tuple is typed Any, and the reshaped sum is an ndarray.
    return cast("np.ndarray", dataset.sum((0, 1)).reshape(3, 3))


def _mirrored_dataset() -> np.ndarray:
    return shifted_spot_dataset().reshape(41, 41, 3, 3)[:, :, ::-1].reshape(41, 41, 9)


def _gaussian_inputs() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[0:7, 0:9]
    return x, y


def _find_misalignment(function: Callable[..., Any], dataset: np.ndarray) -> Any:
    return function(dataset, 75e3, 400.0, 1.4, 640.0)


def _grid_finder(f: Callable[..., Any]) -> tuple[Any, Any]:
    """Return the channel shift and the grid that the grid estimation found."""
    grid = _grid(_sim(f))
    if f.__module__.startswith("s2ism."):
        estimator = f(grid)
        estimator.estimate(shifted_spot_dataset(), 485.0, 600.0, 1.4)
        vars(grid).update(
            (name, value) for name, value in vars(estimator).items() if name != "shift"
        )
        return estimator.shift, grid
    estimate = f(shifted_spot_dataset(), grid, 485.0, 600.0, 1.4)
    return estimate.shift, estimate.grid


def _without_grid_table(printed: tuple[Any, str]) -> tuple[Any, str]:
    """Drop the lines of the grid table that the PSF estimation prints.

    The table lists the fields of the grid, whose names changed.
    """
    result, text = printed
    lines = text.splitlines(keepends=True)
    return result, "".join(
        line for line in lines if line.split(" ", 1)[0] not in _GRID_TABLE
    )


def _psf_from_data(
    function: Callable[..., Any], **options: Any
) -> tuple[tuple[Any, str], Any, Any, Any]:
    sim = _sim(function)
    excitation = _settings(sim)
    emission = _settings(sim, wl=600.0)
    grid = _grid(sim, pxsizez=300)
    result = _printed(
        lambda: function(shifted_spot_dataset(), excitation, emission, grid, **options)
    )
    return _without_grid_table(result), excitation, emission, grid


# the helpers below call the out-of-focus search as `f`, so the adapter that
# drops the curve it now returns reaches the moved function
def _defocus_stack(f: Callable[..., Any], mode: str) -> Any:
    sim = _sim(f)
    grid = _grid(sim, Nx=15, Nz=60, pxsizex=100, pxsizez=25)
    stack = sim.SPAD_PSF_3D(
        grid, _settings(sim), _settings(sim, wl=600.0), stack="positive"
    )
    return f(grid, list(stack), mode=mode, graph=mode == "KL")


def _from_param(f: Callable[..., Any], **options: Any) -> Any:
    sim = _sim(f)
    return f(exPar=_settings(sim), emPar=_settings(sim, wl=600.0), **options)


def _from_param_grid(f: Callable[..., Any], **options: Any) -> Any:
    sim = _sim(f)
    grid = _grid(sim, Nx=15, Nz=20, pxsizex=100, pxsizez=40)
    return f(
        pxsizex=100,
        exPar=_settings(sim),
        emPar=_settings(sim, wl=600.0),
        grid=grid,
        **options,
    )


def _max_discrepancy(f: Callable[..., Any], mode: str, graph: bool) -> Any:
    sim = _sim(f)
    grid = _grid(sim, Nz=30, pxsizez=25)
    curve = np.cos(np.linspace(0, 3 * np.pi, 30)) + np.linspace(0, 1, 30)
    return f(curve, grid, mode, graph)


def _conditioning(f: Callable[..., Any], mode: str, stack: str) -> tuple[Any, Any]:
    sim = _sim(f)
    grid = _grid(sim, Nx=16, Nz=3, pxsizex=200, pxsizez=300)
    return f(
        grid, _settings(sim), _settings(sim, wl=600.0), mode=mode, stack=stack
    ), grid


def _conditioning_input_psf(
    f: Callable[..., Any], mode: str
) -> tuple[Any, list[np.ndarray]]:
    rng = np.random.default_rng(0)
    grid = _grid(_sim(f), Nz=3)
    stack = [
        rng.uniform(0.1, 1, (3, 9, 9, 4)),
        rng.uniform(0.1, 1, (3, 9, 9, 4)),
        rng.uniform(0.1, 1, (3, 9, 9)),
    ]
    return f(grid, mode=mode, input_psf=stack), stack


def _combine_psf_irf(function: Callable[..., Any]) -> Any:
    rng = np.random.default_rng(0)
    return function(rng.uniform(0, 1, (2, 5, 4, 9)), rng.uniform(0, 1, (6, 9)))


def _psf_stack() -> np.ndarray:
    psf = ism_psf()
    return np.stack([psf, np.roll(psf, 2, axis=0)])[:, :31, :31]


def _reconstruction(
    function: Callable[..., Any],
    dataset: np.ndarray | None = None,
    psf: np.ndarray | None = None,
    **options: Any,
) -> tuple[Any, str]:
    dataset = ism_dataset() if dataset is None else dataset
    psf = _psf_stack() if psf is None else psf
    return _printed(
        lambda: function(dataset, psf, **{"max_iter": 3, "process": "cpu", **options})
    )


def _reconstruction_padded(
    function: Callable[..., Any], **options: Any
) -> tuple[Any, str]:
    return _reconstruction(
        function, ism_dataset()[:31, :31], _psf_stack()[:, 5:26, 5:26], **options
    )


def _batch(function: Callable[..., Any]) -> tuple[Any, str]:
    return _printed(
        lambda: function(
            ism_dataset(),
            _psf_stack()[:, 10:21, 10:21],
            [20, 20],
            4,
            max_iter=2,
            process="cpu",
        )
    )


def _data_driven(
    function: Callable[..., Any], **options: Any
) -> tuple[tuple[Any, str], Any]:
    sim = _sim(function)
    excitation = _settings(sim)
    emission = _settings(sim, wl=600.0)
    grid = _grid(sim, pxsizez=300)
    result = _printed(
        lambda: function(
            shifted_spot_dataset(),
            grid,
            excitation,
            emission,
            **{"max_iter": 3, "z_out_of_focus": 300.0, **options},
        )
    )
    return _without_grid_table(result), grid


def _stop_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(0)
    old = torch.from_numpy(rng.uniform(1, 2, (3, 6, 6)))
    return old, old.clone() + torch.from_numpy(rng.uniform(0, 5, (3, 6, 6)))


def _amd_stop(
    function: Callable[..., Any],
    stop: str,
    k: int,
    same: bool,
    pre_flag: bool = True,
    threshold: float = 1e-3,
    max_iter: int = 5,
) -> tuple[Any, str]:
    old, new = _stop_inputs()
    if same:
        new = old.clone()
    return _printed(
        lambda: function(
            old, new, pre_flag, True, stop, max_iter, threshold, float(old.sum()), 3, k
        )
    )


def _amd_update_inputs() -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float
]:
    psf = torch.from_numpy(_psf_stack())
    image = torch.from_numpy(ism_dataset()[:31, :31])
    obj = torch.from_numpy(np.random.default_rng(0).uniform(1, 2, (2, 31, 31)))
    eps = torch.finfo(torch.float).eps
    forward = rfftn(psf, dim=[1, 2], s=[31, 31])
    backward = rfftn(torch.flip(psf, [1, 2]), dim=[1, 2], s=[31, 31])
    return image, obj, forward, backward, eps


def _amd_update(function: Callable[..., Any]) -> Any:
    return function(*_amd_update_inputs())


def _convolution_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(0)
    return (
        torch.from_numpy(rng.uniform(0, 1, (8, 8, 3))),
        torch.from_numpy(rng.uniform(0, 1, (4, 8, 8))),
    )


def _convolution(
    function: Callable[..., Any],
    fourier: tuple[bool, bool] = (False, False),
    **options: Any,
) -> tuple[Any, str]:
    kernel, volume = _convolution_inputs()
    if fourier[0]:
        kernel = rfftn(kernel, dim=[0, 1], s=[8, 8])
    if fourier[1]:
        volume = rfftn(volume, dim=[1, 2], s=[8, 8])
    return _printed(
        lambda: function(kernel, volume, "xyc", "zxy", "xy", fourier=fourier, **options)
    )


def _mcs_signal(function: Callable[..., Any], **options: Any) -> Any:
    with tempfile.TemporaryDirectory() as folder:
        return function(mcs_h5_file(Path(folder) / "file.h5"), **options)


def _mcs_legacy(function: Callable[..., Any], **options: Any) -> Any:
    with tempfile.TemporaryDirectory() as folder:
        return function(mcs_legacy_h5_file(Path(folder) / "file.h5"), **options)


def _plain_h5(function: Callable[..., Any]) -> Any:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "plain.h5"
        with h5py.File(path, "w") as handle:
            handle.create_dataset("values", data=np.arange(4))
        return function(path)


def _loaded_mcs(function: Callable[..., Any]) -> Any:
    with tempfile.TemporaryDirectory() as folder:
        path = mcs_h5_file(Path(folder) / "file.h5")
        dataset, metadata = function(path, data_format="h5")
        try:
            content = (dataset.name, dataset.shape, dataset[...])
        finally:
            dataset.file.close()
        return content, metadata


CASES: list[Case] = [
    Case(f"{DATAIO}:is_mcs_file", lambda f: _mcs_signal(f), "current schema"),
    Case(f"{DATAIO}:is_mcs_file", lambda f: _mcs_legacy(f), "legacy layout"),
    Case(f"{DATAIO}:is_mcs_file", _plain_h5, "plain HDF5 file"),
    Case(f"{DATAIO}:list_mcs_datasets", lambda f: _mcs_signal(f)),
    Case(f"{DATAIO}:load_mcs", lambda f: _mcs_signal(f), "numpy"),
    Case(
        f"{DATAIO}:load_mcs",
        lambda f: _mcs_signal(f, key="aux"),
        "aux dataset",
    ),
    Case(f"{DATAIO}:load_mcs", _loaded_mcs, "HDF5 dataset"),
    Case(f"{DATAIO}:read_mcs_signal", lambda f: _mcs_signal(f), "default"),
    Case(
        f"{DATAIO}:read_mcs_signal",
        lambda f: _mcs_signal(f, dataset="/raw/aux", channel=1, time=0, depth=0),
        "aux channel",
    ),
    Case(
        f"{DATAIO}:read_mcs_signal",
        lambda f: _mcs_signal(f, channel="sum"),
        "channel sum",
    ),
    Case(f"{MAG}:scalar_psf", lambda f: f(*_scalar_psf_inputs())),
    Case(f"{MAG}:scalar_psf_det", lambda f: _detector_psf(_module(f, MAG))),
    Case(f"{MAG}:rect", lambda f: f(np.linspace(-5.0, 5.0, 11), 4.0)),
    Case(f"{MAG}:shift_value", lambda f: f(450.0, 640.0, 660.0, 75e3, 50e3, 1.4)),
    Case(f"{MAG}:loss_shift", lambda f: f(450.0, 60.0, 640.0, 660.0, 75e3, 50e3, 1.4)),
    Case(
        f"{MAG}:loss_minimizer",
        lambda f: _minimizer_inputs(_module(f, MAG), maxiter=200),
        "converged",
    ),
    Case(
        f"{MAG}:loss_minimizer",
        lambda f: _minimizer_inputs(_module(f, MAG), maxiter=2),
        "iteration limit",
    ),
    Case(f"{MAG}:find_mag", lambda f: f(60.0, 640.0, 660.0, 75e3, 50e3, 1.4)),
    Case(f"{SHIFTS}:shift_matrix", lambda f: f(), "rect"),
    Case(f"{SHIFTS}:shift_matrix", lambda f: f("hex"), "hex"),
    Case(f"{SHIFTS}:rotation_matrix", lambda f: f(0.7)),
    Case(f"{SHIFTS}:mirror_matrix", lambda f: f(-1)),
    Case(
        f"{SHIFTS}:crop_shift",
        lambda f: _crop_shift(_module(f, SHIFTS), "rect"),
        "rect",
    ),
    Case(
        f"{SHIFTS}:crop_shift", lambda f: _crop_shift(_module(f, SHIFTS), "hex"), "hex"
    ),
    Case(
        f"{SHIFTS}:transform_shift_vectors",
        lambda f: f([2.5, 0.4, -1], _module(f, SHIFTS).shift_matrix()),
    ),
    Case(
        f"{SHIFTS}:loss_shifts",
        lambda f: f(
            [2.0, 0.3],
            _module(f, SHIFTS).shift_matrix() * 2.5,
            _module(f, SHIFTS).shift_matrix(),
            -1,
        ),
    ),
    Case(
        f"{SHIFTS}:loss_minimizer",
        lambda f: _shift_loss_minimizer(_module(f, SHIFTS), 1, maxiter=500),
        "converged",
    ),
    Case(
        f"{SHIFTS}:loss_minimizer",
        lambda f: _shift_loss_minimizer(_module(f, SHIFTS), -1, maxiter=500),
        "mirrored",
    ),
    Case(
        f"{SHIFTS}:loss_minimizer",
        lambda f: _shift_loss_minimizer(_module(f, SHIFTS), 1, maxiter=2),
        "iteration limit",
    ),
    Case(
        f"{SHIFTS}:find_parameters",
        lambda f: _find_parameters(f, "rect", [2.5, 0.4, -1]),
        "rect, mirrored",
    ),
    Case(
        f"{SHIFTS}:find_parameters",
        lambda f: _find_parameters(f, "rect", [3.0, 1.2, 1]),
        "rect",
    ),
    Case(
        f"{SHIFTS}:find_parameters",
        lambda f: _find_parameters(f, "hex", [2.0, 0.6, 1]),
        "hex",
    ),
    Case(
        f"{SHIFTS}:calc_shift_vectors",
        lambda f: f([2.5, 0.4, -1]),
        "rect",
    ),
    Case(
        f"{SHIFTS}:calc_shift_vectors",
        lambda f: f([2.5, 0.4, 1], "hex"),
        "hex",
    ),
    Case(
        f"{MISALIGNMENT}:gaussian_2d",
        lambda f: f([1.0, 4.0, 3.0, 2.0, 0.1], *_gaussian_inputs()),
    ),
    Case(
        f"{MISALIGNMENT}:residuals",
        lambda f: f(
            [1.0, 4.0, 3.0, 2.0, 0.1],
            *_gaussian_inputs(),
            np.random.default_rng(0).uniform(0, 1, (7, 9)),
        ),
    ),
    Case(
        f"{MISALIGNMENT}:gaussian_fit",
        lambda f: f(_fingerprint(shifted_spot_dataset())),
    ),
    Case(
        f"{MISALIGNMENT}:find_misalignment",
        lambda f: _find_misalignment(f, shifted_spot_dataset()),
        "not mirrored",
    ),
    Case(
        f"{MISALIGNMENT}:find_misalignment",
        lambda f: _find_misalignment(f, _mirrored_dataset()),
        "mirrored",
    ),
    Case(
        f"{MISALIGNMENT}:realign_psf",
        lambda f: f(np.random.default_rng(0).uniform(0, 1, (3, 9, 11, 4))),
    ),
    Case(f"{ESTIMATOR}:GridFinder", _grid_finder),
    Case(
        f"{ESTIMATOR}:psf_width",
        lambda f: f(40, 100, 3, _settings(_sim(f)), 3e3, "positive"),
        "positive",
    ),
    Case(
        f"{ESTIMATOR}:psf_width",
        lambda f: f(40, 100, 3, _settings(_sim(f)), 3e3, "negative"),
        "negative",
    ),
    Case(
        f"{ESTIMATOR}:psf_width",
        lambda f: f(40, 100, 3, _settings(_sim(f)), 3e3, "symmetrical"),
        "symmetrical",
    ),
    Case(f"{ESTIMATOR}:find_upsampling", lambda f: f(60, 4), "target 4"),
    Case(f"{ESTIMATOR}:find_upsampling", lambda f: f(60.0), "default target"),
    Case(f"{ESTIMATOR}:find_upsampling", lambda f: f(25, 2), "target 2"),
    Case(
        f"{ESTIMATOR}:psf_estimator_from_data",
        lambda f: _psf_from_data(f, z_out_of_focus=300.0),
        "downsampled",
    ),
    Case(
        f"{ESTIMATOR}:psf_estimator_from_data",
        lambda f: _psf_from_data(f, z_out_of_focus=300.0, downsample=False),
        "not downsampled",
    ),
    Case(
        f"{ESTIMATOR}:psf_estimator_from_data",
        lambda f: _psf_from_data(f, downsample=False),
        "out-of-focus depth found",
    ),
    Case(
        f"{ESTIMATOR}:psf_estimator_from_data",
        lambda f: _psf_from_data(
            f, z_out_of_focus=300.0, downsample=False, stack="positive"
        ),
        "positive stack",
    ),
    Case(
        f"{ESTIMATOR}:psf_estimator_from_data",
        lambda f: _psf_from_data(
            f, z_out_of_focus=300.0, downsample=False, n_photon_excitation=2
        ),
        "two-photon",
    ),
    Case(
        f"{ESTIMATOR}:psf_estimator_from_data",
        lambda f: _psf_from_data(
            f, z_out_of_focus=300.0, downsample=False, check_alignment=True
        ),
        "alignment checked",
    ),
    Case(
        f"{ESTIMATOR}:find_out_of_focus",
        lambda f: _defocus_stack(f, "KL"),
        "KL",
    ),
    Case(
        f"{ESTIMATOR}:find_out_of_focus",
        lambda f: _defocus_stack(f, "Pearson"),
        "Pearson",
    ),
    Case(
        f"{ESTIMATOR}:find_out_of_focus_from_param",
        lambda f: f(
            100,
            _sim(f).simSettings(mask_sampl=32),
            _sim(f).simSettings(mask_sampl=32, wl=600.0),
            mode="KL",
            stack="positive",
        ),
        "KL from pixel size",
    ),
    Case(
        f"{ESTIMATOR}:find_out_of_focus_from_param",
        lambda f: _from_param(f, pxsizex=100),
        "Pearson from pixel size",
    ),
    Case(
        f"{ESTIMATOR}:find_out_of_focus_from_param",
        lambda f: _from_param_grid(f, mode="KL", stack="positive"),
        "grid, KL",
    ),
    Case(
        f"{ESTIMATOR}:find_max_discrepancy",
        lambda f: _max_discrepancy(f, "KL", False),
        "KL",
    ),
    Case(
        f"{ESTIMATOR}:find_max_discrepancy",
        lambda f: _max_discrepancy(f, "Pearson", True),
        "Pearson, graph",
    ),
    Case(
        f"{ESTIMATOR}:conditioning",
        lambda f: _conditioning(f, "Pearson", "positive"),
        "Pearson",
    ),
    Case(
        f"{ESTIMATOR}:conditioning",
        lambda f: _conditioning(f, "KL", "symmetrical"),
        "KL symmetrical",
    ),
    Case(
        f"{ESTIMATOR}:conditioning",
        lambda f: _conditioning_input_psf(f, "Pearson"),
        "given stack, Pearson",
    ),
    Case(
        f"{ESTIMATOR}:conditioning",
        lambda f: _conditioning_input_psf(f, "KL"),
        "given stack, KL",
    ),
    Case(f"{ESTIMATOR}:combine_psf_irf", _combine_psf_irf),
    Case(f"{S2ISM}:partial_convolution_rfft", lambda f: _convolution(f), "spatial"),
    Case(
        f"{S2ISM}:partial_convolution_rfft",
        lambda f: _convolution(f, (True, False)),
        "Fourier kernel",
    ),
    Case(
        f"{S2ISM}:partial_convolution_rfft",
        lambda f: _convolution(f, (False, True), padding=[8, 8]),
        "Fourier volume",
    ),
    Case(
        f"{S2ISM}:partial_convolution_rfft",
        lambda f: _convolution(f, (True, True)),
        "both in Fourier space",
    ),
    Case(
        f"{S2ISM}:partial_convolution_rfft",
        lambda f: _convolution(f, padding=[12, 12]),
        "padded",
    ),
    Case(f"{S2ISM}:amd_update_fft", _amd_update),
    Case(
        f"{S2ISM}:amd_stop",
        lambda f: _amd_stop(f, "auto", 1, True, pre_flag=True),
        "auto, first time below threshold",
    ),
    Case(
        f"{S2ISM}:amd_stop",
        lambda f: _amd_stop(f, "auto", 1, True, pre_flag=False),
        "auto, second time below threshold",
    ),
    Case(
        f"{S2ISM}:amd_stop",
        lambda f: _amd_stop(f, "auto", 5, False),
        "auto, iteration limit",
    ),
    Case(
        f"{S2ISM}:amd_stop",
        lambda f: _amd_stop(f, "auto", 2, False),
        "auto, still running",
    ),
    Case(
        f"{S2ISM}:amd_stop",
        lambda f: _amd_stop(f, "fixed", 5, False),
        "fixed, iteration limit",
    ),
    Case(
        f"{S2ISM}:amd_stop",
        lambda f: _amd_stop(f, "fixed", 2, False),
        "fixed, still running",
    ),
    Case(
        f"{S2ISM}:max_likelihood_reconstruction",
        lambda f: _reconstruction(f),
        "even image",
    ),
    Case(
        f"{S2ISM}:max_likelihood_reconstruction",
        lambda f: _reconstruction_padded(f),
        "odd image, padded PSF",
    ),
    Case(
        f"{S2ISM}:max_likelihood_reconstruction",
        lambda f: _reconstruction(f, rep_to_save="all"),
        "all iterations",
    ),
    Case(
        f"{S2ISM}:max_likelihood_reconstruction",
        lambda f: _reconstruction_padded(f, rep_to_save=[0, 2]),
        "chosen iterations",
    ),
    Case(
        f"{S2ISM}:max_likelihood_reconstruction",
        lambda f: _reconstruction_padded(f, stop="auto", max_iter=5, threshold=1e-1),
        "auto stop",
    ),
    Case(
        f"{S2ISM}:max_likelihood_reconstruction",
        lambda f: _reconstruction_padded(f, stop="auto", threshold=0.0),
        "auto stop at the iteration limit",
    ),
    Case(
        f"{S2ISM}:max_likelihood_reconstruction",
        lambda f: _reconstruction_padded(f, initialization="sum"),
        "sum initialization",
    ),
    Case(f"{S2ISM}:batch_reconstruction", _batch),
    Case(
        f"{S2ISM}:data_driven_reconstruction",
        lambda f: _data_driven(f),
        "depth given",
    ),
    Case(
        f"{S2ISM}:data_driven_reconstruction",
        lambda f: _data_driven(f, rep_to_save="all", initialization="sum"),
        "all iterations, sum initialization",
    ),
    Case(
        f"{S2ISM}:data_driven_reconstruction",
        lambda f: _data_driven(f, z_out_of_focus="ToFind", downsample=False),
        "depth found, not downsampled",
    ),
]

SKIPPED: dict[str, str] = {}
