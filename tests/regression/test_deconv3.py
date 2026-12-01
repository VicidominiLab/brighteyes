"""Reproduce measured-data notebook stages from fixed raw inputs."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from brighteyes import datasets

from ..equivalence._focus import assert_focus_split
from ..equivalence._registry import Legacy
from ._diagnostics import array_tolerances, record_focus_inputs, write_report
from ._examples import numerical_arrays

FOCUS_MAPS = ("focus-ism/focus_ism_in", "focus-ism/focus_ism_out")


def test_deconv3_matches_saved_notebook_results(
    cpu_environment: None,
    reference_arrays: Callable[..., None],
    diagnostics_dir: Path | None,
) -> None:
    """Reproduce each measured-data notebook stage and its saved arrays."""
    raw_path = datasets.fetch("tomm20-deconv3-raw-small")
    psf_path = datasets.fetch("tomm20-deconv3-psf-small")
    reference = Path(__file__).parents[1] / "data" / "deconv3"
    manifest = json.loads((reference / "manifest.json").read_text("utf-8"))
    with np.load(raw_path, allow_pickle=False) as archive:
        raw = archive["raw"]
    with np.load(psf_path, allow_pickle=False) as archive:
        psf = archive["psf_ism"]
    np.random.seed(0)
    torch.manual_seed(0)
    namespace: dict[str, Any] = {
        "np": np,
        "torch": torch,
        "data": raw,
        "meta": SimpleNamespace(dx=manifest["raw_input"]["pixel_size_um"]),
        "pxsizex": manifest["raw_input"]["pixel_size_um"] * 1e3,
        # the notebook's modules, under the names it used and called the old way
        "apr": Legacy("brighteyes_ism.analysis.APR_lib"),
        "fISM": Legacy("brighteyes_ism.analysis.FocusISM_lib"),
        "s2": Legacy("s2ism.s2ism"),
        "psf_sim": Legacy("brighteyes_ism.simulation.PSF_sim"),
        "est": Legacy("s2ism.psf_estimator"),
        "psf_ism": psf,
        "psf_in": psf[1],
        "psf_out": psf[0],
        "psf": psf[1].sum(-1),
        "psf_closed": psf[1, :, :, 12],
    }
    for stage in manifest["stages"]:
        if stage["name"] == "focus-ism" and diagnostics_dir is not None:
            size = namespace["Nx"]
            record_focus_inputs(
                namespace["dset"],
                namespace["dset"][
                    size // 4 : -size // 4 + 1, size // 4 : -size // 4 + 1, :
                ],
                diagnostics_dir,
            )
        expected_path = reference / stage["file"]
        assert hashlib.sha256(expected_path.read_bytes()).hexdigest() == stage["sha256"]
        exec(  # noqa: S102
            compile(stage["executed_source"], f"notebook-cell-{stage['cell']}", "exec"),
            namespace,
        )
        if stage["cell"] == 7:
            exec(  # noqa: S102
                compile(manifest["psf_capture"]["source"], "notebook-cell-13", "exec"),
                namespace,
            )
            assert (
                namespace["opt_out_of_focus_plane"]
                == manifest["psf_capture"]["optimal_depth_nm"]
            )
            reference_arrays(namespace["psf_ism"], psf, "psf-generation/psf_ism")
        actual = {
            key: array
            for name in stage["variables"]
            for key, array in numerical_arrays(namespace[name], name).items()
        }
        with np.load(expected_path, allow_pickle=False) as expected:
            assert set(actual) == set(expected.files)
            for key, array in actual.items():
                if f"{stage['name']}/{key}" in FOCUS_MAPS:
                    continue
                reference_arrays(array, expected[key], f"{stage['name']}/{key}")
            if stage["name"] == "focus-ism":
                size = namespace["Nx"]
                passed = False
                try:
                    # the batched fit can split a pixel otherwise by more than
                    # the tolerance in two ways: where the cost is nearly flat
                    # along the weight or the width of the background, it stops
                    # closer to the minimum than SciPy did, and where the cost
                    # has two minima of almost equal depth, its start from the
                    # width bound can end in the minimum SciPy did not reach;
                    # such a pixel passes when its split costs less than any
                    # split with the reference's background weight, found by
                    # fitting the width the reference lacks
                    assert_focus_split(
                        (actual["focus_ism_in"], actual["focus_ism_out"]),
                        (expected["focus_ism_in"], expected["focus_ism_out"]),
                        namespace["dset"],
                        namespace["dset"][
                            size // 4 : -size // 4 + 1, size // 4 : -size // 4 + 1, :
                        ],
                        atol=(
                            array_tolerances["focus-ism/focus_ism_in"][1],
                            array_tolerances["focus-ism/focus_ism_out"][1],
                        ),
                    )
                    passed = True
                finally:
                    if diagnostics_dir is not None:
                        for label in FOCUS_MAPS:
                            key = label.removeprefix("focus-ism/")
                            write_report(
                                actual[key],
                                expected[key],
                                label,
                                diagnostics_dir,
                                passed=passed,
                            )
