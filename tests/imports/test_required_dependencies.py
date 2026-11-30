import subprocess
import sys

import pytest

# None in sys.modules would make a submodule import fail on the submodule's
# name; an uninstalled package fails on its own name, as this finder does
CHECK = """
import importlib.abc
import sys


class Uninstalled(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] == sys.argv[1]:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)


sys.meta_path.insert(0, Uninstalled())
import brighteyes.mcs.dataprep

try:
    brighteyes.mcs.dataprep.Alignment
except ImportError as error:
    print(type(error).__name__, error.name)
"""


@pytest.mark.parametrize("package", ["scipy", "torch"])
def test_dataprep_names_missing_dependency(package: str) -> None:
    """Raise the error that names a required package missing from the environment."""
    result = subprocess.run(
        [sys.executable, "-c", CHECK, package],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.split() == ["ModuleNotFoundError", package]
