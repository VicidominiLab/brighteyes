import numpy as np
import pytest

from brighteyes.common import (
    estimate_lifetime_from_circular_mean,
    estimate_lifetime_from_decay_window,
    estimate_lifetime_from_log_fit,
)
from brighteyes.mcs.dataprep import Alignment

from ..equivalence._inputs import periodic_decay

PERIOD_NS = 25.0


@pytest.mark.parametrize("mode", ["log", "circmean", "birfi"])
def test_flism_and_calibration_share_one_lifetime_estimator(mode: str) -> None:
    """Give the reference lifetime of a calibration fit with the shared estimator."""
    t, reference = periodic_decay(
        tau_ns=2.0, delay_ns=3.0, bins=256, counts=200000.0, seed=1
    )
    data = periodic_decay(tau_ns=2.5, delay_ns=6.0, bins=256, counts=40000.0)[1]
    dt_ns = PERIOD_NS / t.size
    match mode:
        case "log":
            expected = estimate_lifetime_from_log_fit(
                reference, t, dt_ns, t.size, PERIOD_NS
            )[0]
        case "circmean":
            expected = estimate_lifetime_from_circular_mean(
                reference,
                t0_ns=(int(np.argmax(reference)) + 0.5) * dt_ns,
                repetition_rate_MHz=1e3 / PERIOD_NS,
            )
        case "birfi":
            expected = estimate_lifetime_from_decay_window(t, reference)
    result = Alignment.fit_data_with_ref_or_irf(
        t, data, PERIOD_NS, ref=reference, tau_ref=mode
    )
    assert result["tau_ref"] == expected
