"""Check that only `brighteyes.plotting` needs matplotlib."""

import subprocess
import sys

from .test_imports import MODULES

# None in sys.modules makes every import of matplotlib, or of a package that
# imports it, fail as it does where matplotlib is not installed
WITHOUT_MATPLOTLIB = """
import importlib
import sys

sys.modules["matplotlib"] = None
try:
    for name in sys.argv[1:]:
        importlib.import_module(name)
except ImportError as error:
    print(type(error).__name__, error)
"""


def _import_without_matplotlib(*names: str) -> str:
    result = subprocess.run(
        [sys.executable, "-c", WITHOUT_MATPLOTLIB, *names],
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
    assert _import_without_matplotlib(*computations) == ""


def test_plotting_names_the_extra() -> None:
    """Raise an `ImportError` naming `brighteyes[plot]` when matplotlib is missing."""
    output = _import_without_matplotlib("brighteyes.plotting")
    assert output.startswith("ImportError ")
    assert "brighteyes[plot]" in output
