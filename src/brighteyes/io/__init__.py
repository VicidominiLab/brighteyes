"""Read BrightEyes MCS files and write analysis outputs into them."""

from ._builder import OutputBuilder, build_output
from ._calibration_results import load_calibration_fit_traces, load_calibration_summary
from ._fingerprint import (
    channel_fingerprint,
    fingerprint_hash,
    fingerprint_hash_attributes,
)
from ._legacy import (
    MCSMetadata,
    load_legacy,
    load_legacy_metadata,
    print_legacy_metadata,
)
from ._reader import (
    DatasetInfo,
    Signal,
    is_mcs_file,
    list_datasets,
    load_default_irf,
    load_default_output,
    load_default_ref,
    load_raw,
    load_virtual_channel,
    read_signal,
)
from ._structure import show_structure, show_structure_html
from ._writers import (
    OutputProduct,
    ensure_output_group,
    resolve_run_id,
    write_attributes,
    write_output_run,
)

__all__ = [
    "DatasetInfo",
    "MCSMetadata",
    "OutputBuilder",
    "OutputProduct",
    "Signal",
    "build_output",
    "channel_fingerprint",
    "ensure_output_group",
    "fingerprint_hash",
    "fingerprint_hash_attributes",
    "is_mcs_file",
    "list_datasets",
    "load_calibration_fit_traces",
    "load_calibration_summary",
    "load_default_irf",
    "load_default_output",
    "load_default_ref",
    "load_legacy",
    "load_legacy_metadata",
    "load_raw",
    "load_virtual_channel",
    "print_legacy_metadata",
    "read_signal",
    "resolve_run_id",
    "show_structure",
    "show_structure_html",
    "write_attributes",
    "write_output_run",
]
