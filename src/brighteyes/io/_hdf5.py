"""Look up datasets in an HDF5 file."""

from __future__ import annotations

from typing import TYPE_CHECKING

import h5py

if TYPE_CHECKING:
    from collections.abc import Iterable


def first_dataset(group: h5py.Group, paths: Iterable[str]) -> h5py.Dataset | None:
    """Return the dataset at the first of `paths` that names one, or `None`.

    Each path is read relative to `group`, with its leading and trailing
    slashes removed; an empty path or one that names a group is skipped.
    """
    for path in paths:
        key = str(path).strip("/")
        if key and key in group and isinstance(group[key], h5py.Dataset):
            return group[key]
    return None
