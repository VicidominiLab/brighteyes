"""Check that the locked groups and the plot extra install what notebooks import."""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DISTRIBUTIONS = {"skimage": "scikit-image"}


def notebook_imports() -> set[str]:
    """Collect the top-level modules that the notebooks' code cells import."""
    modules: set[str] = set()
    for notebook in ROOT.glob("examples/**/*.ipynb"):
        for cell in json.loads(notebook.read_text("utf-8"))["cells"]:
            if cell["cell_type"] != "code":
                continue
            lines = "".join(cell["source"]).splitlines()
            source = "\n".join(
                line for line in lines if not line.lstrip().startswith(("%", "!"))
            )
            for node in ast.walk(ast.parse(source)):
                match node:
                    case ast.Import(names=names):
                        modules.update(alias.name.partition(".")[0] for alias in names)
                    case ast.ImportFrom(module=str(module), level=0):
                        modules.add(module.partition(".")[0])
    return modules


def test_examples_group_locks_every_notebook_import() -> None:
    """Lock a distribution for every module the example notebooks import."""
    exported = subprocess.run(
        [
            "uv",
            "export",
            "--frozen",
            "--no-hashes",
            "--group",
            "dev",
            "--group",
            "examples",
            "--extra",
            "plot",
        ],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    locked = set(re.findall(r"^([a-z0-9-]+)==", exported, re.MULTILINE))
    modules = notebook_imports() - sys.stdlib_module_names - {"brighteyes"}
    assert {
        name for name in modules if DISTRIBUTIONS.get(name, name) not in locked
    } == set()
