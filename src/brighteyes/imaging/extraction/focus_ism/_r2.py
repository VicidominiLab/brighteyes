"""Measures of how well a model fits data."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import ArrayLike


def r2_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Return the coefficient of determination of a prediction.

    A constant `y_true` scores 1.0 when the prediction matches it exactly and
    0.0 otherwise.
    """
    true = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    numerator = ((true - pred) ** 2).sum(dtype=np.float64)
    denominator = ((true - np.average(true)) ** 2).sum(dtype=np.float64)
    if denominator == 0:
        return 1.0 if numerator == 0 else 0.0
    return float(1 - numerator / denominator)
