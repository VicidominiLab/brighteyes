# brighteyes

> [!CAUTION]
> Currently work in progress, unstable. Do not use yet.

brighteyes is a Python toolbox for image scanning microscopy (ISM) and fluorescence lifetime ISM (FLISM) with array detectors. It includes the MCS file readers and calibration tools used by the imaging workflows.

Code written for the original BrightEyes-ISM, s2ISM, birfi, BrightEyes-FLISM and MCS packages needs new imports; [Moving from the original packages](docs/migration.md) lists them.

## Installation

A plain install gives the whole library, the MCS readers and calibration tools included, with every package it needs:

```
pip install brighteyes
```

Computations run on an NVIDIA GPU only with a CUDA build of torch, and which build pip installs depends on the platform. On Windows, the torch wheel on PyPI runs on the CPU only, so a GPU needs the CUDA build from the PyTorch download index. On Linux, the PyPI wheel already includes CUDA, and the CPU build from the same index is a much smaller install for a machine without a GPU. To get the build you need, install torch first with the command that the selector on [pytorch.org](https://pytorch.org/get-started/locally/) gives for your system, then install brighteyes; pip keeps the torch already installed. The CUDA builds bundle the CUDA runtime, so a GPU needs only the NVIDIA driver, not the CUDA toolkit.

## Development

Install the package and its development dependencies with `uv sync --locked --group dev`. Build the pure Python package with `uv build`.
