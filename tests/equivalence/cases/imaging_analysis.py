"""Equivalence cases for `brighteyes_ism.analysis`."""

from collections.abc import Callable
from typing import Any, cast

import numpy as np

from .._compare import assert_same
from .._focus import assert_focus_split
from .._inputs import CHANNELS, SIZE, ism_dataset, ism_psf, ism_series
from .._registry import SKIP_GUI, SKIP_PLOT_ONLY, Case

APR = "brighteyes_ism.analysis.APR_lib"
DECONV = "brighteyes_ism.analysis.Deconv_lib"
FRC = "brighteyes_ism.analysis.FRC_lib"
FOCUS = "brighteyes_ism.analysis.FocusISM_lib"
GRAPH = "brighteyes_ism.analysis.Graph_lib"
TOOLS = "brighteyes_ism.analysis.Tools_lib"

REF = 12


def _summed_series() -> np.ndarray:
    # ndarray.sum with an axis is typed Any, and the sum is an ndarray.
    return cast("np.ndarray", ism_series().sum(axis=2))


def _frc_images() -> tuple[np.ndarray, np.ndarray]:
    series = ism_series()
    return series[:, :, 0, REF], series[:, :, 1, REF]


def _meshgrid() -> tuple[np.ndarray, np.ndarray]:
    axis = np.arange(SIZE) - SIZE // 2
    return np.meshgrid(axis, axis)


def _focus_image() -> np.ndarray:
    return _summed_series()[:20, :20]


def _focus_calibration() -> np.ndarray:
    return _summed_series()[8:24, 8:24]


def _close_image(old: object, new: object) -> None:
    # the transforms run in another library, which changes the last digits
    np.testing.assert_allclose(
        cast("np.ndarray", new), cast("np.ndarray", old), rtol=1e-12
    )


def _close_fit(old: object, new: object) -> None:
    # the batched fit reaches the least-squares minimum, which SciPy's fit
    # missed by up to 1.2e-7 relative on this pixel
    for old_value, new_value in zip(
        cast("tuple[Any, ...]", old), cast("tuple[Any, ...]", new), strict=True
    ):
        np.testing.assert_allclose(new_value, old_value, rtol=1e-6)


def _focus_split(
    image: np.ndarray, sigma_B_bound: float = 2, apr: bool = True
) -> Callable[[object, object], None]:
    """Return a comparison of focusISM's results by the rule of the deconv3 reference."""

    def compare(old: object, new: object) -> None:
        old_maps = cast("tuple[np.ndarray, ...]", old)
        new_maps = cast("tuple[np.ndarray, ...]", new)
        assert_same(old_maps[2], new_maps[2])
        assert_focus_split(
            (new_maps[0], new_maps[1]),
            (old_maps[0], old_maps[1]),
            image,
            _focus_calibration(),
            sigma_B_bound=sigma_B_bound,
            apr=apr,
            # the tolerances of the deconv3 focus-ISM reference, in counts
            atol=(0.1, 0.1),
        )

    return compare


# each field of the original color map, with its name on the moved class
COLOR_MAP_FIELDS = {
    "var_bounds": "value_range",
    "int_bounds": "intensity_range",
    "equalize": "equalize",
    "colormap": "colormap",
}


def _color_map(call: Callable[[], Any]) -> tuple[Any, Any, dict[str, Any]]:
    color_map = call()
    moved = call.__module__.startswith("brighteyes.")
    names = {old: new if moved else old for old, new in COLOR_MAP_FIELDS.items()}
    setattr(color_map, names["var_bounds"], [0, 1])
    setattr(color_map, names["int_bounds"], [0, 20])
    image = color_map.image(ism_dataset()[:, :, 0], ism_dataset()[:, :, 1] / 20)
    fields = {old: getattr(color_map, name) for old, name in names.items()}
    return image, color_map.colorbar(16), fields


def _kl_inputs() -> tuple[np.ndarray, np.ndarray]:
    dset = ism_dataset()
    return dset[:, :, 0] + 1, np.moveaxis(dset[:, :, 1:4], -1, 0) + 1


def _gauss_mult_var(call: Callable[..., Any]) -> Any:
    x, y = _meshgrid()
    return call(x, y, np.array([1.0, -2.0]), np.array([[9.0, 2.0], [2.0, 16.0]]))


CASES: list[Case] = [
    Case(f"{APR}:hann2d", lambda f: f((SIZE, SIZE + 4))),
    Case(f"{APR}:ShiftVectors", lambda f: f(_summed_series(), 10, REF, filter_sigma=1)),
    Case(
        f"{APR}:ShiftVectors",
        lambda f: f(_summed_series(), 10, REF, apodize=False),
        "no apodization, no filter",
    ),
    Case(
        f"{APR}:Reassignment",
        lambda f: f(np.random.default_rng(1).normal(0, 1.5, (25, 2)), ism_dataset()),
        "interp",
    ),
    Case(
        f"{APR}:Reassignment",
        lambda f: f(
            np.random.default_rng(1).normal(0, 1.5, (25, 2)),
            ism_dataset(),
            mode="fourier",
        ),
        "fourier",
    ),
    Case(f"{APR}:APR", lambda f: f(_summed_series(), 10, REF, pxsize=0.05), "interp"),
    Case(
        f"{APR}:APR",
        lambda f: f(_summed_series(), 10, REF, pxsize=0.05, mode="fourier"),
        "fourier",
    ),
    Case(f"{DECONV}:PadDataset", lambda f: f(ism_dataset(), 3)),
    Case(
        f"{DECONV}:UnpadDataset",
        lambda f: f(np.pad(ism_dataset(), ((3, 3), (3, 3), (0, 0))), 3),
    ),
    Case(
        f"{DECONV}:MultiImg_RL_FFT",
        lambda f: f(ism_psf(), ism_dataset(), max_iter=3),
        "last",
        _close_image,
    ),
    Case(
        f"{DECONV}:MultiImg_RL_FFT",
        lambda f: f(
            ism_psf(),
            ism_dataset(),
            max_iter=3,
            bkg=np.full((SIZE + 4, SIZE + 4, CHANNELS), 0.1),
            pad=2,
            reg=0.01,
        ),
        "last, padded",
        _close_image,
    ),
    Case(
        f"{DECONV}:MultiImg_RL_FFT",
        lambda f: f(ism_psf(), ism_dataset(), max_iter=3, out="all"),
        "all",
        _close_image,
    ),
    Case(
        f"{FRC}:smooth",
        lambda f: f(np.linspace(0, 1, 20), np.random.default_rng(0).normal(size=20)),
    ),
    Case(f"{FRC}:hann2d", lambda f: f(SIZE), "square"),
    Case(f"{FRC}:hann2d", lambda f: f(SIZE, SIZE + 6), "rectangular"),
    Case(
        f"{FRC}:radial_profile",
        lambda f: f(ism_dataset()[:, :, 0], (SIZE // 2, SIZE // 2)),
        "real",
    ),
    Case(
        f"{FRC}:radial_profile",
        lambda f: f(
            np.fft.fftshift(np.fft.fft2(ism_dataset()[:, :, 0])), (SIZE // 2, SIZE // 2)
        ),
        "complex",
    ),
    Case(f"{FRC}:FRC", lambda f: f(*_frc_images())),
    Case(
        f"{FRC}:fixed_threshold", lambda f: f(np.linspace(1, 0, 50), 1 / 7), "crossing"
    ),
    Case(
        f"{FRC}:fixed_threshold",
        lambda f: f(np.linspace(1, 0.5, 50), 1 / 7),
        "no crossing",
    ),
    Case(
        f"{FRC}:nsigma_threshold",
        lambda f: f(
            np.linspace(0, 1 / np.sqrt(2), 23),
            np.linspace(1, 0, 2300),
            np.zeros((32, 32)),
            3,
        ),
    ),
    Case(f"{FRC}:FRC_resolution", lambda f: f(*_frc_images(), px=0.05), "fixed"),
    Case(
        f"{FRC}:FRC_resolution", lambda f: f(*_frc_images(), method="3sigma"), "3sigma"
    ),
    Case(
        f"{FRC}:FRC_resolution", lambda f: f(*_frc_images(), method="5sigma"), "5sigma"
    ),
    Case(f"{FRC}:FRC_resolution", lambda f: f(*_frc_images(), smoothing="fit"), "fit"),
    Case(f"{FRC}:timeFRC", lambda f: f(ism_series()[:, :, :, REF], px=0.05), "even"),
    Case(
        f"{FRC}:timeFRC",
        lambda f: f(ism_series()[:, :, :3, REF], method="3sigma"),
        "odd, 3sigma",
    ),
    Case(
        f"{FOCUS}:fingerprint_model",
        lambda f: f(np.random.default_rng(0).normal(size=(2, 25)), 1.0, 1.5, 0.1),
    ),
    Case(f"{FOCUS}:gaussian", lambda f: f(*_meshgrid(), 1.0, -1.0, 2.0, 3.0)),
    Case(
        f"{FOCUS}:gaussian_model",
        lambda f: f(np.random.default_rng(0).normal(size=(2, 25)), 1.0, 0.3, 4.0),
    ),
    Case(f"{FOCUS}:FitFingerprint", lambda f: f(_focus_calibration())),
    Case(
        f"{FOCUS}:pixel_fit_1",
        lambda f: f(_summed_series()[10, 10], 1.2, 4.0),
        "fit",
        _close_fit,
    ),
    Case(
        f"{FOCUS}:pixel_fit_1",
        lambda f: f(_summed_series()[10, 10], 1.2, 4.0, threshold=1e9),
        "below threshold",
    ),
    Case(
        f"{FOCUS}:pixel_fit_2",
        lambda f: f(_summed_series()[10, 10], 1.2),
        "fit",
        _close_fit,
    ),
    Case(
        f"{FOCUS}:pixel_fit_2",
        lambda f: f(_summed_series()[10, 10], 1.2, 2.0, threshold=1e9),
        "below threshold",
    ),
    Case(
        f"{FOCUS}:focusISM",
        lambda f: f(
            _focus_image(),
            calibration=_focus_calibration(),
            parallelize=False,
        ),
        "apr, summed",
        _focus_split(_focus_image()),
    ),
    Case(
        f"{FOCUS}:focusISM",
        lambda f: f(
            _focus_image(),
            sigma_B_bound=3,
            apr=False,
            calibration=_focus_calibration(),
            sum_results=False,
            parallelize=False,
        ),
        "no apr, per channel",
        _focus_split(_focus_image(), sigma_B_bound=3, apr=False),
    ),
    Case(f"{GRAPH}:ColorMap2D", _color_map),
    Case(f"{TOOLS}:sigmoid", lambda f: f(np.linspace(0, 1, 50), 0.3, 0.05)),
    Case(f"{TOOLS}:Reorder", lambda f: f(ism_dataset(), "xyc"), "add dimensions"),
    Case(
        f"{TOOLS}:Reorder", lambda f: f(ism_dataset(), "cyx", "xyc"), "same dimensions"
    ),
    Case(
        f"{TOOLS}:Reorder",
        lambda f: f(f(ism_dataset(), "xyc"), "rzxytc", "xyc"),
        "remove dimensions",
    ),
    Case(
        f"{TOOLS}:CropEdge",
        lambda f: f(ism_dataset(), npx=3, edges="lrud", order="xyc"),
    ),
    Case(f"{TOOLS}:DownSample", lambda f: f(ism_dataset(), ds=2, order="xyc")),
    Case(f"{TOOLS}:UpSample", lambda f: f(ism_dataset(), us=2, order="xyc"), "even"),
    Case(
        f"{TOOLS}:UpSample",
        lambda f: f(ism_dataset(), us=3, npx="odd", order="xyc"),
        "odd",
    ),
    Case(f"{TOOLS}:fingerprint", lambda f: f(ism_dataset()), "summed"),
    Case(
        f"{TOOLS}:fingerprint",
        lambda f: f(np.moveaxis(ism_series(), 2, 0), volumetric=True),
        "volumetric",
    ),
    Case(f"{TOOLS}:kl_divergence", lambda f: f(*_kl_inputs()), "relative entropy"),
    Case(
        f"{TOOLS}:kl_divergence",
        lambda f: f(*_kl_inputs(), intensity_offset=True),
        "intensity offset",
    ),
    Case(
        f"{TOOLS}:kl_divergence",
        lambda f: f(*_kl_inputs(), normalize_entries=True),
        "normalized",
    ),
    Case(f"{TOOLS}:GaussMultVar", _gauss_mult_var),
]

SKIPPED: dict[str, str] = {
    f"{FRC}:plotFRC": SKIP_PLOT_ONLY,
    f"{FOCUS}:Selector": SKIP_GUI,
    f"{GRAPH}:ShowImg": SKIP_PLOT_ONLY,
    f"{GRAPH}:ShowStack": SKIP_PLOT_ONLY,
    f"{GRAPH}:StackSlider": SKIP_PLOT_ONLY,
    f"{GRAPH}:ShowDataset": SKIP_PLOT_ONLY,
    f"{GRAPH}:PlotShiftVectors": SKIP_PLOT_ONLY,
    f"{GRAPH}:ShowFingerprint": SKIP_PLOT_ONLY,
    f"{GRAPH}:show_flim": SKIP_PLOT_ONLY,
    f"{GRAPH}:depth_stack": SKIP_PLOT_ONLY,
}
