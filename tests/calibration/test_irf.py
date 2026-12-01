import numpy as np
import torch

from brighteyes.calibration import clean_irf


def test_clean_irf_takes_a_tensor_numpy_cannot_convert() -> None:
    """Clean an IRF stack held in a tensor that requires its gradient."""
    time = torch.arange(32.0)
    stack = torch.stack(
        [torch.exp(-((time - center) ** 2) / 2) for center in (5.0, 20.0)], dim=1
    ).requires_grad_(True)

    expected = clean_irf(stack.detach().numpy())

    np.testing.assert_array_equal(clean_irf(stack), expected)
