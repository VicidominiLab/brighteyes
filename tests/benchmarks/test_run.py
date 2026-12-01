"""Check the options of the benchmark runner."""

import subprocess
import sys
from pathlib import Path

import pytest

RUN = Path(__file__).parents[2] / "benchmarks" / "run.py"


@pytest.mark.parametrize("repeat", ["0", "-1"])
def test_run_rejects_a_repeat_count_below_one(repeat: str, tmp_path: Path) -> None:
    """Stop with a usage error and write no file when `--repeat` is below 1."""
    output = tmp_path / "timings.json"
    # without CUDA a GPU run stops before the first timing, so a runner that
    # lets the count through fails here instead of timing every benchmark
    result = subprocess.run(
        [
            sys.executable,
            RUN,
            "--device",
            "gpu",
            "--repeat",
            repeat,
            "--output",
            output,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert "--repeat" in result.stderr
    assert not output.exists()
