"""Time each benchmarked algorithm and write the timings to a JSON file.

Run it from the repository root, for example:

    uv run python benchmarks/run.py --device cpu --repeat 3 --output timings.json
"""

import argparse
import json
from pathlib import Path

import birfi
import flism_phasor_map
import focus_ism
import frc
import lifetime_fit_maps
import multi_image_deconvolution
import numpy as np
import s2ism
import torch

from brighteyes.common import select_device

BENCHMARKS = (
    lifetime_fit_maps,
    focus_ism,
    flism_phasor_map,
    frc,
    birfi,
    multi_image_deconvolution,
    s2ism,
)


def main() -> None:
    """Run every benchmark on the chosen device and write one JSON file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.repeat < 1:
        parser.error("--repeat must be at least 1")
    # resolving the device first stops a GPU run without CUDA before any timing
    device = select_device(arguments.device)
    results = {
        "device": str(device),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "repeat": arguments.repeat,
        "benchmarks": {
            module.__name__: {
                "inputs": list(module.INPUTS),
                "seconds": module.benchmark(arguments.device, arguments.repeat),
            }
            for module in BENCHMARKS
        },
    }
    arguments.output.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
