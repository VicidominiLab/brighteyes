"""Capture the phasors that folding `calculate_phasor` into `phasor` changes.

The phasors come from the original packages of the `reference` dependency
group, on the inputs of the equivalence tests. Run the script from the
repository root with that group, naming the directory to write to:

    uv run --group reference python scripts/capture_phase2_references.py tests/data/phase2

A capture already in the directory is kept.
"""

import argparse
import importlib.util
from importlib.metadata import version
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
from brighteyes_flism import tools_phasor
from brighteyes_flism.flism_data import FlimData
from brighteyes_mcs_dataprep.alignment import Alignment

INPUTS = Path(__file__).resolve().parents[1] / "tests" / "equivalence" / "_inputs.py"
ZERO_CHANNEL = 3
PERIOD_NS = 25.0


def equivalence_inputs() -> ModuleType:
    """Load the module that builds the inputs of the equivalence tests."""
    spec = importlib.util.spec_from_file_location("equivalence_inputs", INPUTS)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {INPUTS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def capture() -> dict[str, np.ndarray]:
    """Compute the phasors with the original FLISM and calibration packages."""
    inputs = equivalence_inputs()
    stack_2d = inputs.flim_stack().sum((0, 1))
    stack_2d[:, ZERO_CHANNEL] = 0
    arrays = {
        "source": np.array(
            ", ".join(
                f"{name} {version(name)}"
                for name in ("brighteyes-flism", "brighteyes-mcs-dataprep")
            )
        ),
        "zero_channel": np.array(ZERO_CHANNEL),
    }
    for name, histograms in (
        ("1d", inputs.decay_histogram()),
        ("2d", stack_2d),
        ("3d", inputs.flim_stack().sum(-1)),
    ):
        for threshold in (0, 1):
            arrays[f"calculate_phasor_{name}_threshold_{threshold}"] = np.asarray(
                tools_phasor.calculate_phasor(histograms, threshold=threshold)
            )
    arrays["calculate_irf_correction"] = np.asarray(
        tools_phasor.calculate_irf_correction(inputs.decay_histogram(), 256)
    )
    decay = inputs.periodic_decay(tau_ns=2.5, delay_ns=6.0, counts=4000.0)[1]
    for harmonic in (1, 2, 3):
        phasor, phase, delay = Alignment.phasor_delay_from_hist(
            decay, PERIOD_NS, harmonic=harmonic
        )
        arrays[f"phasor_delay_{harmonic}_phasor"] = np.asarray(phasor)
        arrays[f"phasor_delay_{harmonic}_phase"] = np.asarray(phase)
        arrays[f"phasor_delay_{harmonic}_delay"] = np.asarray(delay)
    data = FlimData(freq_exc=40e6)
    data.data_hist = inputs.flim_stack().sum((0, 1))
    data.data_hist_irf = inputs.flim_reference_stack().sum((0, 1))
    data.data_laser_hist = inputs.flim_stack().sum((0, 1, 3))
    data.data_laser_hist_irf = np.roll(inputs.flim_reference_stack().sum((0, 1, 3)), 3)
    arrays |= {
        "flim_data_hist": data.data_hist,
        "flim_data_hist_irf": data.data_hist_irf,
        "flim_data_laser_hist": data.data_laser_hist,
        "flim_data_laser_hist_irf": data.data_laser_hist_irf,
        "flim_global": np.asarray(data.calculate_phasor_global()),
        "flim_global_irf": np.asarray(data.calculate_phasor_global_irf()),
        "flim_laser": np.asarray(data.calculate_phasor_laser()),
        "flim_laser_irf": np.asarray(data.calculate_phasor_laser_irf()),
        "flim_corrected": np.asarray(data.phasor_global_corrected()),
        "flim_corrected_irf": np.asarray(data.phasor_global_corrected_irf()),
    }
    return arrays


def main() -> None:
    """Write the capture unless the output directory already holds one."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "phasors.npz"
    if path.exists():
        print(f"kept {path}")
        return
    # mypy checks an unpacked dict against allow_pickle: bool too
    np.savez_compressed(path, **cast("dict[str, Any]", capture()))
    print(f"wrote {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
