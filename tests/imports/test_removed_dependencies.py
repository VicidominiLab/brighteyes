import subprocess
import sys

from .test_imports import MODULES

REMOVED = (
    "einops",
    "joblib",
    "pandas",
    "psf_generator",
    "skimage",
    "sklearn",
    "statsmodels",
    "torchvision",
    "tqdm",
    "zernikepy",
)

# torch and pooch import tqdm whenever it is installed, so sys.modules cannot
# tell who imported it; the check records the imports brighteyes code runs
CHECK = """
import builtins
import importlib
import sys

imported = set()
builtin_import = builtins.__import__


def record(name, globals=None, locals=None, fromlist=(), level=0):
    importer = (globals or {}).get("__name__", "")
    if level == 0 and importer.partition(".")[0] == "brighteyes":
        imported.add(name.partition(".")[0])
    return builtin_import(name, globals, locals, fromlist, level)


builtins.__import__ = record
for name in sys.argv[1:]:
    importlib.import_module(name)
print(" ".join(sorted(imported.intersection(REMOVED))))
"""


def test_brighteyes_never_imports_removed_dependencies() -> None:
    """Import every brighteyes module without importing a removed dependency."""
    result = subprocess.run(
        [sys.executable, "-c", f"REMOVED = {REMOVED!r}\n{CHECK}", *MODULES],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == ""
