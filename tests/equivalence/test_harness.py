import random
import sys
from collections import Counter
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from brighteyes.io import load_raw, read_signal

from ._compare import assert_same
from ._inputs import mcs_h5_file
from ._registry import Case, new_path, resolve, run


class _Box:
    def __init__(self, value: Any) -> None:
        self.value = value


def _same_named_boxes(old_value: Any, new_value: Any) -> tuple[Any, Any]:
    """Build two instances of different classes that share one name."""

    def make(value: Any) -> Any:
        class Box:
            def __init__(self, value: Any) -> None:
                self.value = value

        return Box(value)

    return make(old_value), make(new_value)


def _same_named_callables(old_value: Any, new_value: Any) -> tuple[Any, Any]:
    """Build two callable instances of different classes that share one name."""

    def make(value: Any) -> Any:
        class Net:
            def __init__(self, value: Any) -> None:
                self.value = value

            def __call__(self) -> Any:
                return self.value

        return Net(value)

    return make(old_value), make(new_value)


def test_compare_rejects_different_values() -> None:
    """Raise AssertionError for values, dtypes, keys, types and attributes that differ."""
    cases = [
        (np.array([1.0, 2.0]), np.array([1.0, 2.5])),
        (np.array([1, 2]), np.array([1.0, 2.0])),
        (torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.5])),
        (np.array([1, "a"], dtype=object), np.array([1, "b"], dtype=object)),
        ({"a": 1}, {"b": 1}),
        ((1, 2), [1, 2]),
        (True, 1),
        (pd.Series([1.0]), pd.Series([1.0 + 1e-9])),
        (pd.DataFrame({"x": [1.0]}), pd.DataFrame({"x": [1.0 + 1e-9]})),
        # numpy accepts an integer mask and the stubs only list booleans.
        (np.ma.array([1, 2], mask=[0, 1]), np.ma.array([1, 3], mask=[0, 1])),  # type: ignore[arg-type]
        # numpy accepts an integer mask and the stubs only list booleans.
        (np.ma.array([1, 2], mask=[0, 1]), np.ma.array([1, 2], mask=[0, 0])),  # type: ignore[arg-type]
        # numpy accepts an integer mask and the stubs only list booleans.
        (np.ma.array([1, 2], mask=[0, 1]), np.array([1, 2])),  # type: ignore[arg-type]
        (np.matrix([[1, 2]]), np.array([[1, 2]])),
        _same_named_boxes(1, 2),
        _same_named_callables(1, 2),
    ]
    for old, new in cases:
        with pytest.raises(AssertionError):
            assert_same(old, new)


def test_compare_accepts_equal_values() -> None:
    """Accept equal arrays with NaN, data frames, tensors, objects and self references."""
    nested = {"a": np.array([1.0, np.nan]), "b": [np.float64(2.0), (1, "x", None)]}
    assert_same(
        nested, {"a": np.array([1.0, np.nan]), "b": [np.float64(2.0), (1, "x", None)]}
    )
    frame = pd.DataFrame({"x": [1, 2], "y": [0.5, np.nan]})
    assert_same(frame, frame.copy())
    assert_same(torch.arange(3.0), torch.arange(3.0))
    # numpy accepts an integer mask and the stubs only list booleans.
    assert_same(np.ma.array([1, 2], mask=[0, 1]), np.ma.array([1, 2], mask=[0, 1]))  # type: ignore[arg-type]
    assert_same(*_same_named_boxes(1, 1))
    assert_same(*_same_named_callables(1, 1))

    old, new = _Box(None), _Box(None)
    old.value, new.value = old, new
    assert_same(old, new)


def test_compare_names_the_path_of_a_difference() -> None:
    """Put the path of the differing element in the failure message."""
    with pytest.raises(AssertionError, match=r"result\[\"g\"\]\[1\]"):
        assert_same({"g": [1, 2]}, {"g": [1, 3]})


def test_exact_relocations_preserve_class_members(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve a class member after its containing class moves."""
    monkeypatch.setattr(
        "tests.equivalence._registry.paths",
        {"sample.old:Counter": "collections:Counter"},
    )
    method = resolve(new_path("sample.old:Counter.most_common"))
    assert method(Counter("aab"), 1) == [("a", 2)]


def test_exact_relocations_distinguish_same_named_functions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Resolve identical old names to their distinct destination functions."""
    monkeypatch.setattr(
        "tests.equivalence._registry.paths",
        {"sample.first:reduce": "builtins:sum", "sample.second:reduce": "builtins:max"},
    )
    assert resolve(new_path("sample.first:reduce"))([1, 2, 3]) == 6
    assert resolve(new_path("sample.second:reduce"))([1, 2, 3]) == 3


def test_declared_removal_has_no_new_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse to resolve a definition intentionally removed from the package."""
    monkeypatch.setattr(
        "tests.equivalence._registry.removed",
        {"brighteyes_ism.analysis.Tools_lib:low_pass": "removed from imaging"},
    )
    with pytest.raises(ValueError, match="removed name"):
        new_path("brighteyes_ism.analysis.Tools_lib:low_pass")


def test_member_relocation_renames_a_method(monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve a static method of an old class to a module-level function."""
    monkeypatch.setattr(
        "tests.equivalence._registry.members",
        {"pkg.old:Holder.method": "pkg.new:function"},
    )
    assert new_path("pkg.old:Holder.method") == "pkg.new:function"


def test_adapter_wraps_only_the_new_side(monkeypatch: pytest.MonkeyPatch) -> None:
    """Call the merged function through its adapter and the old one directly."""
    old, new = ModuleType("sample_old"), ModuleType("sample_new")
    old.twice = lambda x: 2 * x  # type: ignore[attr-defined]
    new.times = lambda x, k: k * x  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sample_old", old)
    monkeypatch.setitem(sys.modules, "sample_new", new)
    monkeypatch.setattr(
        "tests.equivalence._registry.paths", {"sample_old:twice": "sample_new:times"}
    )
    monkeypatch.setattr(
        "tests.equivalence._registry.adapters",
        {"sample_old:twice": lambda new: lambda x: new(x, 2)},
    )
    run(Case("sample_old:twice", lambda f: f(3)))


def test_compare_rejects_unknown_type() -> None:
    """Raise TypeError naming the type of an object without vars()."""
    with pytest.raises(TypeError, match="memoryview"):
        assert_same(memoryview(b"ab"), memoryview(b"ab"))


def test_run_resolves_new_path() -> None:
    """Map each old package prefix to its new location."""
    assert (
        new_path("brighteyes_ism.simulation.utils:x")
        == "brighteyes.imaging.simulation.utils:x"
    )
    assert (
        new_path("brighteyes_ism.analysis.APR_lib:APR") == "brighteyes.imaging.apr:apr"
    )
    assert new_path("brighteyes_flism.tools:x") == "brighteyes.imaging.flism.tools:x"
    assert new_path("brighteyes_flism.tools_phasor:find_shifts_irf_data") == (
        "brighteyes.imaging.flism:find_irf_shifts"
    )


def test_new_path_maps_the_new_packages() -> None:
    """Map each moved package prefix to its location and refuse a lookalike name."""
    assert new_path("brighteyes_mcs_reader.reader:read_signal") == (
        "brighteyes.io:read_signal"
    )
    with pytest.raises(ValueError):
        new_path("brighteyes_mcs_reader.reader:x")
    assert new_path("brighteyes_mcs_dataprep.h5_data_calibrator:H5DataCalibrator") == (
        "brighteyes.calibration:Calibrator"
    )
    with pytest.raises(ValueError):
        new_path("brighteyes_mcs_dataprep.h5_output_writers:x")
    assert (
        new_path("s2ism.s2ism:batch_reconstruction")
        == "brighteyes.imaging.s2ism:reconstruct_in_batches"
    )
    assert new_path("birfi.x:y") == "brighteyes.imaging.birfi.x:y"
    with pytest.raises(ValueError):
        new_path("s2ism_extra:x")


def test_run_seeds_each_call() -> None:
    """Seed the random generators identically before the old and the new call."""
    run(
        Case(
            "brighteyes_ism.analysis.Tools_lib:kl_divergence",
            call=lambda f: (
                f.__qualname__,
                np.random.rand(3),
                random.random(),
                torch.rand(3),
            ),
        )
    )


def test_run_detects_a_change() -> None:
    """Raise when the old and the new object give different results."""
    with pytest.raises(AssertionError):
        run(
            Case(
                "brighteyes_ism.analysis.Tools_lib:kl_divergence",
                call=lambda f: f.__module__,
            )
        )


def test_mcs_h5_file_is_readable(tmp_path: Path) -> None:
    """Open the generated file with the reader and read a signal and the raw payload."""
    path = mcs_h5_file(tmp_path / "sample.h5")
    assert read_signal(path).data.shape == (4, 5, 8)
    assert load_raw(path, "aux").shape == (1, 1, 4, 5, 8, 2)
