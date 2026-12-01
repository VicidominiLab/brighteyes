"""Check that the public names follow one naming style."""

import importlib
import inspect
import pkgutil
import re

from matplotlib.colors import Colormap

import brighteyes

PACKAGES = [
    module.name
    for module in pkgutil.walk_packages(brighteyes.__path__, prefix="brighteyes.")
    if module.ispkg and not any(part.startswith("_") for part in module.name.split("."))
]
SNAKE_CASE = re.compile(r"[a-z][a-z0-9]*(_[a-z0-9]+)*")
PASCAL_CASE = re.compile(r"[A-Z][A-Za-z0-9]*")
UPPER_CASE = re.compile(r"[A-Z][A-Z0-9]*(_[A-Z0-9]+)*")


def _misnamed(package: str) -> list[str]:
    module = importlib.import_module(package)
    wrong = []
    for name in getattr(module, "__all__", []):
        value = getattr(module, name)
        if inspect.isclass(value):
            style = PASCAL_CASE
        elif inspect.isroutine(value):
            style = SNAKE_CASE
        elif isinstance(value, Colormap):
            continue
        else:
            style = UPPER_CASE if name.isupper() else PASCAL_CASE
        if not style.fullmatch(name):
            wrong.append(f"{package}.{name}")
    return wrong


def test_public_names_follow_the_style() -> None:
    """Name functions in snake_case and classes in PascalCase in every `__all__`."""
    wrong = [name for package in PACKAGES for name in _misnamed(package)]
    assert not wrong, "\n".join(wrong)
