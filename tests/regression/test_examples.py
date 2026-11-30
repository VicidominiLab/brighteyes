"""Compare example computations with fixed numerical reference outputs."""

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from brighteyes import datasets

from ._diagnostics import assert_reference
from ._examples import execute

data_dir = Path(__file__).parents[1] / "data"
manifest = json.loads((data_dir / "manifest.json").read_text("utf-8"))


def check_capture(name: str, entry: dict[str, Any], input_path: Path) -> None:
    """Check that provenance describes the frozen files and computation."""
    metadata = json.loads((data_dir / entry["capture"]).read_text("utf-8"))
    assert metadata["example"] == name
    assert metadata["source_revision"] == "9d7f078"
    for key, value in entry.items():
        assert metadata[key] == value, key
    assert metadata["comparison"] == {"exact": True}
    assert metadata["seeds"] == {"numpy": 0, "torch": 0, "python": 0}
    assert metadata["environment"]["device"] == "cpu"
    for key, path in (
        ("inputs", input_path),
        ("outputs", data_dir / entry["expected"]),
    ):
        recorded = metadata[key]
        assert recorded["filename"] == path.name
        assert recorded["size"] == path.stat().st_size
        assert recorded["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    with np.load(data_dir / entry["expected"], allow_pickle=False) as expected:
        assert metadata["outputs"]["arrays"] == {
            key: {"shape": list(expected[key].shape), "dtype": str(expected[key].dtype)}
            for key in expected.files
        }


@pytest.mark.parametrize("name, entry", tuple(manifest.items()), ids=tuple(manifest))
def test_example_matches_saved_cpu_result(
    name: str, entry: dict[str, Any], reference_arrays: Callable[..., None]
) -> None:
    """Reproduce each saved numerical example result from its fixed input."""
    if entry["status"] == "unavailable":
        pytest.skip(entry["reason"])
    input_path = datasets.fetch(entry["dataset"])
    with np.load(input_path, allow_pickle=False) as archive:
        inputs = {key: archive[key] for key in archive.files}
    if entry["status"] == "known_failure":
        with pytest.raises(RuntimeError, match=entry["error"]["match"]):
            execute(name, inputs, entry["parameters"])
        return
    check_capture(name, entry, input_path)
    actual = execute(name, inputs, entry["parameters"])
    with np.load(data_dir / entry["expected"], allow_pickle=False) as expected:
        assert set(actual) == set(expected.files)
        for key, value in actual.items():
            reference_arrays(value, expected[key], f"{name}/{key}")


@pytest.mark.parametrize("field", ("parameters", "sha256", "shape"))
def test_capture_rejects_changed_metadata(
    field: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reject provenance that no longer describes the recorded computation."""
    entry = manifest["ism-apr"]
    metadata = json.loads((data_dir / entry["capture"]).read_text("utf-8"))
    match field:
        case "parameters":
            metadata["parameters"]["usf"] += 1
        case "sha256":
            metadata["outputs"]["sha256"] = "0" * 64
        case "shape":
            metadata["outputs"]["arrays"]["result_1"]["shape"][0] += 1
    (tmp_path / "imaging").mkdir()
    (tmp_path / entry["capture"]).write_text(json.dumps(metadata), encoding="utf-8")
    shutil.copyfile(data_dir / entry["expected"], tmp_path / entry["expected"])
    monkeypatch.setattr(f"{__name__}.data_dir", tmp_path)
    with pytest.raises(AssertionError):
        check_capture("ism-apr", entry, datasets.fetch(entry["dataset"]))


def test_regression_rejects_changed_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail the example regression when one computed pixel changes."""
    original = execute

    def changed_result(*args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        result = original(*args, **kwargs)
        result["result_1"][0, 0, 0] += 1
        return result

    monkeypatch.setattr(f"{__name__}.execute", changed_result)
    with pytest.raises(AssertionError, match="Arrays are not equal"):
        test_example_matches_saved_cpu_result(
            "ism-apr", manifest["ism-apr"], assert_reference
        )
