"""Check that the example notebooks use only names brighteyes defines."""

import ast
import json
from importlib import import_module
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = sorted(ROOT.glob("examples/**/*.ipynb"))


def _cells(notebook: Path) -> list[ast.Module]:
    trees = []
    for cell in json.loads(notebook.read_text("utf-8"))["cells"]:
        if cell["cell_type"] == "code":
            lines = "".join(cell["source"]).splitlines()
            trees.append(
                ast.parse(
                    "\n".join(
                        line
                        for line in lines
                        if not line.lstrip().startswith(("%", "!"))
                    )
                )
            )
    return trees


def _is_brighteyes(module: str) -> bool:
    return module == "brighteyes" or module.startswith("brighteyes.")


def _attribute(owner: object, name: str) -> object:
    # a submodule is an attribute of its package only once it is imported
    try:
        return getattr(owner, name)
    except AttributeError:
        if not isinstance(owner, ModuleType):
            raise
        return import_module(f"{owner.__name__}.{name}")


def _chain(node: ast.Attribute) -> tuple[str, list[str]] | None:
    names: list[str] = []
    value: ast.expr = node
    while isinstance(value, ast.Attribute):
        names.insert(0, value.attr)
        value = value.value
    return (value.id, names) if isinstance(value, ast.Name) else None


def missing_names(notebook: Path) -> list[str]:
    """Return each brighteyes name the notebook uses that does not resolve."""
    trees = _cells(notebook)
    nodes = [node for tree in trees for node in ast.walk(tree)]
    bound: dict[str, object] = {}
    missing: list[str] = []
    for node in nodes:
        match node:
            case ast.Import(names=aliases):
                for alias in aliases:
                    if _is_brighteyes(alias.name):
                        module = import_module(alias.name)
                        if alias.asname is None:
                            bound["brighteyes"] = import_module("brighteyes")
                        else:
                            bound[alias.asname] = module
            case ast.ImportFrom(module=str(module), level=0) if _is_brighteyes(module):
                for alias in node.names:
                    try:
                        value = _attribute(import_module(module), alias.name)
                    except (AttributeError, ImportError):
                        missing.append(f"{module}.{alias.name}")
                    else:
                        bound[alias.asname or alias.name] = value
    assigned = {
        node.id
        for node in nodes
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    for node in nodes:
        if not isinstance(node, ast.Attribute):
            continue
        chain = _chain(node)
        if chain is None or chain[0] not in bound or chain[0] in assigned:
            continue
        owner = bound[chain[0]]
        for name in chain[1]:
            try:
                owner = _attribute(owner, name)
            except (AttributeError, ImportError):
                missing.append(".".join([chain[0], *chain[1]]))
                break
    return sorted(set(missing))


@pytest.mark.parametrize(
    "notebook", NOTEBOOKS, ids=[str(path.relative_to(ROOT)) for path in NOTEBOOKS]
)
def test_notebook_names_resolve(notebook: Path) -> None:
    """Resolve every brighteyes name that an example notebook imports or uses."""
    assert missing_names(notebook) == []
