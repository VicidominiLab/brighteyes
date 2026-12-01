import json
import subprocess
import sys

from .test_imports import MODULES

ALLOWED = {
    "common": set(),
    "io": {"common"},
    "calibration": {"common", "io"},
    # what is left of mcs becomes calibration, so it may import what calibration may
    "mcs": {"common", "io"},
    "imaging": {"common", "io", "calibration", "mcs"},
}

# the recorder resolves relative imports, which is how brighteyes modules
# import each other, and names the package each side belongs to
CHECK = """
import builtins
import importlib
import importlib.util
import json
import sys

edges = set()
builtin_import = builtins.__import__


def package_of(module):
    parts = module.split(".")
    return parts[1] if parts[0] == "brighteyes" and len(parts) > 1 else None


def record(name, globals=None, locals=None, fromlist=(), level=0):
    globals = globals or {}
    importer = package_of(globals.get("__name__", ""))
    if importer is not None:
        target = name
        if level > 0:
            target = importlib.util.resolve_name(
                "." * level + name, globals.get("__package__")
            )
        imported = {package_of(target)}
        if target == "brighteyes":
            imported = set(fromlist or ())
        for package in imported - {None, importer}:
            edges.add((importer, package))
    return builtin_import(name, globals, locals, fromlist, level)


builtins.__import__ = record
for name in sys.argv[1:]:
    importlib.import_module(name)
print(json.dumps(sorted(edges)))
"""


def test_packages_import_in_one_direction() -> None:
    """Import each package only from the packages the layout places below it."""
    result = subprocess.run(
        [sys.executable, "-c", CHECK, *MODULES],
        check=True,
        capture_output=True,
        text=True,
    )
    wrong = [
        f"{importer} imports {imported}"
        for importer, imported in json.loads(result.stdout)
        if importer in ALLOWED and imported not in ALLOWED[importer]
    ]
    assert not wrong, "\n".join(wrong)
