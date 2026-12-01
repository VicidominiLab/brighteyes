"""Check that only `brighteyes.plotting` needs the `plot` extra."""

import subprocess
import sys

import pytest

from .test_imports import MODULES

# None in sys.modules makes every import of the module, or of a package that
# imports it, fail as it does where the module is not installed
WITHOUT_MODULE = """
import importlib
import sys

sys.modules[sys.argv[1]] = None
try:
    for name in sys.argv[2:]:
        importlib.import_module(name)
except ImportError as error:
    print(type(error).__name__, error)
"""


def _import_without(missing: str, *names: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", WITHOUT_MODULE, missing, *names],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def test_computations_import_without_matplotlib() -> None:
    """Import every module outside `brighteyes.plotting` without matplotlib."""
    computations = [
        name
        for name in MODULES
        if name != "brighteyes.plotting" and not name.startswith("brighteyes.plotting.")
    ]
    assert _import_without("matplotlib", *computations) == ""


@pytest.mark.parametrize("missing", ["matplotlib", "matplotlib_scalebar"])
def test_plotting_names_the_extra(missing: str) -> None:
    """Raise an `ImportError` naming `brighteyes[plot]` without a module of it."""
    output = _import_without(missing, "brighteyes.plotting")
    assert output.startswith("ImportError ")
    assert "brighteyes[plot]" in output
