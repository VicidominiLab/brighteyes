# Origin: VicidominiLab/BrightEyes-MCS-DataPrep, tests/test_period_ns_prevents_dfd_fallback.py at 821248e.
import json
from pathlib import Path
from typing import cast

import h5py
import numpy as np

from brighteyes.mcs.dataprep.h5_data_calibrator import H5DataCalibrator


def test_payload_copy_adds_symmetric_source_shape_dtype_attrs(tmp_path: Path) -> None:
    """Record the source path, shape and dtype on a copied payload dataset."""
    path = tmp_path / "copy_payload.h5"
    data = np.arange(6, dtype=np.uint8).reshape(1, 1, 1, 1, 3, 2)

    with h5py.File(path, "w") as h5:
        source = h5.create_dataset("data_channels_extra", data=data)
        raw = h5.create_group("raw")
        # required=True makes the copy return a dataset, never None
        copied = cast(
            "h5py.Dataset",
            H5DataCalibrator._copy_payload_dataset(
                h5,
                raw,
                "data_channels_extra",
                "aux",
                {"source_input_path": "/data_channels_extra"},
                required=True,
            ),
        )

        assert copied.name == "/raw/aux"
        assert copied.attrs["actual_source_path"] == source.name
        assert json.loads(copied.attrs["shape_json"]) == list(data.shape)
        assert copied.attrs["dtype_preserved_from_source"] == np.bool_(True)


def test_analog_adc_calibration_attrs_default_to_nan_per_channel() -> None:
    """Default the analog ADC calibration to NaN for every channel."""
    attrs = H5DataCalibrator._analog_adc_calibration_attrs(2)

    assert attrs["adc_calibration_formula"] == (
        "voltage_v = adc_offset_v + adc_slope_v_per_adc_unit * adc_counts"
    )
    assert np.isnan(attrs["adc_offset_v"])
    assert np.isnan(attrs["adc_slope_v_per_adc_unit"])

    channel_offsets = json.loads(attrs["adc_channel_offset_v_json"])
    channel_slopes = json.loads(attrs["adc_channel_slope_v_per_adc_unit_json"])
    assert len(channel_offsets) == 2
    assert len(channel_slopes) == 2
    assert all(np.isnan(value) for value in channel_offsets)
    assert all(np.isnan(value) for value in channel_slopes)
