from pathlib import Path

import pytest

from brighteyes.mcs.dataprep import H5OutputBuilder


def test_builder_rejects_an_unknown_device_before_it_builds(tmp_path: Path) -> None:
    """Refuse an unknown shifted-sum device when the builder is created."""
    with pytest.raises(ValueError, match="device must be"):
        H5OutputBuilder(tmp_path / "data.h5", shifted_sum_backend="numpy")
