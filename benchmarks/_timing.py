"""Time a call the way every benchmark does."""

import time
from collections.abc import Callable

import torch


def _wait_for_cuda() -> None:
    # CUDA runs kernels asynchronously, so a timer stopped before they finish
    # measures only the launch
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


def time_call(function: Callable[[], object], repeat: int) -> list[float]:
    """Return the seconds each of `repeat` calls of `function` takes.

    One untimed call comes first, so that loaded libraries, caches and CUDA
    kernels do not count. Each timing ends when CUDA has finished the work
    the call queued, whenever the call used CUDA.
    """
    function()
    _wait_for_cuda()
    timings = []
    for _ in range(repeat):
        start = time.perf_counter()
        function()
        _wait_for_cuda()
        timings.append(time.perf_counter() - start)
    return timings
