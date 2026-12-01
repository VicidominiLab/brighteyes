"""The choice of the torch device a computation runs on."""

from __future__ import annotations

import torch


def select_device(device: str | torch.device = "auto") -> torch.device:
    """Return the torch device that `device` names.

    `"auto"` gives the first CUDA device when torch finds CUDA and the CPU
    otherwise. `"cpu"` gives the CPU, `"gpu"` or its alias `"cuda"` gives
    the first CUDA device, and `"cuda:1"` the CUDA device of that index. A
    `torch.device` is returned as given.

    Raises
    ------
    RuntimeError
        If `device` names a CUDA device and torch finds no CUDA device.
    ValueError
        If `device` is any other string.
    """
    match device:
        case torch.device():
            return device
        case "auto":
            return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        case "cpu":
            return torch.device("cpu")
        case "gpu" | "cuda":
            name = "cuda:0"
        case str() if device.startswith("cuda:") and device[5:].isdigit():
            name = device
        case _:
            raise ValueError(
                "device must be 'auto', 'cpu', 'gpu', 'cuda' or 'cuda:<index>', "
                f"not {device!r}"
            )
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"device={device!r} needs CUDA, but torch finds no CUDA device"
        )
    return torch.device(name)
