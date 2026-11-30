import pytest
import torch

from brighteyes.common import select_device


def test_auto_uses_the_cpu_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fall back to the CPU when CUDA is unavailable and the choice is auto."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device("auto") == torch.device("cpu")


def test_auto_uses_the_gpu_with_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    """Choose the first CUDA device when CUDA is available and the choice is auto."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device("auto") == torch.device("cuda:0")


def test_gpu_without_cuda_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse an explicit GPU request on a machine without CUDA."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    for name in ("gpu", "cuda"):
        with pytest.raises(RuntimeError, match="CUDA"):
            select_device(name)


def test_given_device_is_kept() -> None:
    """Return a torch.device unchanged."""
    assert select_device(torch.device("cpu")) == torch.device("cpu")


def test_unknown_choice_raises() -> None:
    """Reject a device name other than auto, cpu and gpu."""
    for name in ("tpu", "GPU"):
        with pytest.raises(ValueError, match="'auto', 'cpu' or 'gpu'"):
            select_device(name)
