import subprocess
import sys

import numpy as np
import torch
from scipy.optimize import curve_fit

from brighteyes.common import fit_batched

LOWER = (0.0, 0.05, -10.0)
UPPER = (np.inf, 50.0, 10.0)


def _decay(t: np.ndarray, amplitude: float, tau: float, offset: float) -> np.ndarray:
    return amplitude * np.exp(-t / tau) + offset


def _decay_jacobian(
    t: np.ndarray, amplitude: float, tau: float, offset: float
) -> np.ndarray:
    decay = np.exp(-t / tau)
    return np.stack([decay, amplitude * t / tau**2 * decay, np.ones_like(t)], axis=1)


def _batched_decay(
    t: torch.Tensor, parameters: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    amplitude, tau, offset = parameters[:, :1], parameters[:, 1:2], parameters[:, 2:]
    return amplitude * torch.exp(-t / tau) + offset


def _noisy_decays(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(20261201)
    t = np.linspace(0.0, 20.0, 64)
    truth = np.stack(
        [
            rng.uniform(50.0, 500.0, count),
            rng.uniform(0.5, 6.0, count),
            rng.uniform(-2.0, 2.0, count),
        ],
        axis=1,
    )
    clean = truth[:, :1] * np.exp(-t / truth[:, 1:2]) + truth[:, 2:]
    return t, clean + rng.normal(0.0, 2.0, clean.shape), truth


def _fit(
    t: np.ndarray, y: np.ndarray, initial: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    return fit_batched(
        _batched_decay,
        torch.from_numpy(t),
        torch.from_numpy(y),
        torch.from_numpy(initial),
        torch.tensor(LOWER, dtype=torch.float64),
        torch.tensor(UPPER, dtype=torch.float64),
        device="cpu",
    )


def test_fit_batched_matches_curve_fit() -> None:
    """Reproduce SciPy's curve_fit on 200 noisy decays within 1e-6 relative."""
    t, y, truth = _noisy_decays(200)
    initial = truth * np.array([0.7, 1.4, 0.0]) + np.array([0.0, 0.0, 0.5])
    expected = np.stack(
        [
            curve_fit(
                _decay,
                t,
                curve,
                p0=start,
                bounds=(LOWER, UPPER),
                jac=_decay_jacobian,
                ftol=1e-14,
                xtol=1e-14,
                gtol=1e-14,
            )[0]
            for curve, start in zip(y, initial)
        ]
    )
    parameters, converged = _fit(t, y, initial)
    assert converged.all()
    np.testing.assert_allclose(parameters.numpy(), expected, rtol=1e-6)


def test_fit_with_nan_data_is_flagged_alone() -> None:
    """Flag a fit whose data hold NaN and leave the other fits of the batch as they were."""
    t, y, truth = _noisy_decays(3)
    alone, _ = _fit(t, y[[0, 2]], truth[[0, 2]])
    y[1, 5] = np.nan
    parameters, converged = _fit(t, y, truth)
    assert converged.tolist() == [True, False, True]
    np.testing.assert_array_equal(parameters[[0, 2]].numpy(), alone.numpy())


def test_fit_stays_within_the_bounds() -> None:
    """Stop a lifetime at its upper bound when the data ask for a longer one."""
    t, y, truth = _noisy_decays(1)
    upper = torch.tensor((np.inf, 0.9 * truth[0, 1], 10.0), dtype=torch.float64)
    parameters, converged = fit_batched(
        _batched_decay,
        torch.from_numpy(t),
        torch.from_numpy(y),
        torch.from_numpy(truth),
        torch.tensor(LOWER, dtype=torch.float64),
        upper,
        device="cpu",
    )
    assert converged.all()
    assert parameters[0, 1] == upper[1]


def test_fit_runs_in_the_dtype_of_the_data() -> None:
    """Return float32 parameters for float32 data with a float64 time axis."""
    t, y, truth = _noisy_decays(2)
    parameters, _ = _fit(t, y.astype(np.float32), truth)
    assert parameters.dtype == torch.float32


FIRST_FIT = """
import torch
from brighteyes.common import fit_batched

t = torch.linspace(0.0, 1.0, 8, dtype=torch.float64)
fit_batched(
    lambda x, p, rows: p[:, :1] * x,
    t,
    2.0 * t[None],
    torch.ones(1, 1, dtype=torch.float64),
    torch.full((1,), -10.0, dtype=torch.float64),
    torch.full((1,), 10.0, dtype=torch.float64),
    device="cpu",
)
"""


def test_first_fit_of_a_process_raises_no_future_warning() -> None:
    """Run the first batched fit of a fresh interpreter with FutureWarning as an error."""
    subprocess.run(
        [sys.executable, "-W", "error::FutureWarning", "-c", FIRST_FIT], check=True
    )
