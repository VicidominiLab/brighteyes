"""Check preservation of numerical reference data."""

import json
import os
import runpy
import subprocess
import tempfile
from collections.abc import Generator
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import pytest


@pytest.fixture
def checkout_tmp_path() -> Generator[Path, None, None]:
    """Keep relative-path test files on the checkout's filesystem volume."""
    with tempfile.TemporaryDirectory(
        prefix=".capture-test-", dir=Path(__file__).parents[2]
    ) as temporary:
        yield Path(temporary)


@pytest.fixture
def capture() -> dict[str, Any]:
    """Load the capture command without executing its entry point."""
    return runpy.run_path(str(Path("scripts/capture_example_results.py")))


def test_crop_preserves_nonspatial_axes(capture: dict[str, Any]) -> None:
    """Crop spatial axes without reducing time bins or detector channels."""
    source = np.arange(2 * 3 * 40 * 44 * 7 * 9).reshape(2, 3, 40, 44, 7, 9)
    cropped, selection = capture["crop_spatial"](source, (2, 3), size=32)
    np.testing.assert_array_equal(cropped, source[:, :, 4:36, 6:38, :, :])
    assert selection == [[0, 2], [0, 3], [4, 36], [6, 38], [0, 7], [0, 9]]


def test_capture_refuses_existing_results(
    capture: dict[str, Any], tmp_path: Path
) -> None:
    """Refuse to replace a previous reference result."""
    output = tmp_path / "baseline"
    output.mkdir()
    original = output / "outputs.npz"
    np.savez(original, image=np.ones((2, 3)))
    content = original.read_bytes()
    with pytest.raises(FileExistsError):
        capture["write_capture"](
            output,
            {"input": np.zeros((2, 3))},
            {"image": np.zeros((2, 3))},
            {"source_revision": "9d7f078"},
        )
    assert original.read_bytes() == content


def test_capture_preserves_output_values(
    capture: dict[str, Any], tmp_path: Path
) -> None:
    """Persist outputs separately from the inputs used to compute them."""
    expected = np.arange(6, dtype=np.float32).reshape(2, 3)
    capture["write_capture"](
        tmp_path / "baseline",
        {"input": expected},
        {"image": expected + 1},
        {"source_revision": "9d7f078"},
    )
    with np.load(tmp_path / "baseline" / "outputs.npz", allow_pickle=False) as data:
        np.testing.assert_array_equal(data["image"], expected + 1, strict=True)
    metadata = json.loads((tmp_path / "baseline/metadata.json").read_text("utf-8"))
    assert metadata["outputs"]["arrays"] == {
        "image": {"shape": [2, 3], "dtype": "float32"}
    }


def test_capture_reference_survives_replaced_pr_history(
    capture: dict[str, Any],
) -> None:
    """Keep the reference source available without the replaced PR branches."""
    subprocess.run(
        ["git", "merge-base", "--is-ancestor", capture["source_revision"], "HEAD"],
        cwd=Path(__file__).parents[2],
        check=True,
        capture_output=True,
    )


@pytest.mark.skipif(
    find_spec("brighteyes_ism") is None,
    reason="the fixed source imports libraries only the reference group installs",
)
def test_capture_uses_reference_source_with_relative_cache(
    checkout_tmp_path: Path,
) -> None:
    """Run the fixed source from a cache path relative to the checkout."""
    root = Path(__file__).parents[2]
    subprocess.run(
        [
            "uv",
            "run",
            "--no-sync",
            "python",
            "scripts/capture_example_results.py",
            "--example",
            "ism-apr",
            "--cache",
            os.path.relpath(checkout_tmp_path / "cache", root),
            "--output",
            str(checkout_tmp_path / "capture"),
        ],
        cwd=root,
        check=True,
        capture_output=True,
    )
    with (
        np.load(
            checkout_tmp_path / "capture/outputs.npz", allow_pickle=False
        ) as output,
        np.load("tests/data/imaging/ism-apr.npz", allow_pickle=False) as expected,
    ):
        assert set(output.files) == set(expected.files)
        for name in expected.files:
            np.testing.assert_array_equal(output[name], expected[name], strict=True)
