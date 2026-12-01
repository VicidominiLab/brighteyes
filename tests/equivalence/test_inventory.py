import inspect
import pkgutil
import sys
from collections.abc import Iterable
from importlib import import_module
from typing import cast

import pytest

from ._registry import Case, new_path, resolve
from ._relocations import removed, retired, retired_cases
from .cases import ALL_CASES, ALL_SKIPPED

OLD_PACKAGES = (
    "brighteyes_ism",
    "brighteyes_flism",
    "brighteyes_mcs_reader",
    "brighteyes_mcs_dataprep",
    "s2ism",
    "birfi",
)
OLD_MODULES: tuple[str, ...] = ()


def _raise(name: str) -> None:
    # The importer calls onerror inside its except block, so an exception is active.
    raise cast("BaseException", sys.exception())


def public_names() -> set[str]:
    """Return the `module:name` path of every public function and class of the old packages."""
    names = set()
    modules = list(OLD_MODULES)
    for name in OLD_PACKAGES:
        package = import_module(name)
        modules.append(name)
        modules += [
            info.name
            for info in pkgutil.walk_packages(
                package.__path__, name + ".", onerror=_raise
            )
        ]
    for module_name in modules:
        for name, obj in vars(import_module(module_name)).items():
            if (
                not name.startswith("_")
                and (inspect.isroutine(obj) or inspect.isclass(obj))
                and obj.__module__ == module_name
            ):
                names.add(f"{module_name}:{name}")
    return names


def _top_level(paths: Iterable[str]) -> set[str]:
    return {
        f"{module}:{qualname.partition('.')[0]}"
        for module, qualname in (path.split(":") for path in paths)
    }


def check_inventory(
    inventory: set[str], cases: list[Case], skipped: dict[str, str]
) -> None:
    """Require coverage, a removal or a retirement for each original definition."""
    declared = {case.old for case in cases} | skipped.keys()
    covered = _top_level(declared)
    assert not covered & removed.keys(), "removed names still registered"
    assert not (declared | covered) & retired.keys(), "retired names still registered"
    covered |= removed.keys() | _top_level(retired.keys())
    missing = sorted(inventory - covered)
    stale = sorted(covered - inventory)
    unresolved = []
    for path in sorted(skipped):
        try:
            resolve(new_path(path))
        except (ImportError, AttributeError) as error:
            unresolved.append(f"{path}: {error!r}")
    assert not missing and not stale and not unresolved, (
        f"{len(missing)} names have no case:\n"
        + "\n".join(missing)
        + f"\n{len(stale)} paths name nothing:\n"
        + "\n".join(stale)
        + f"\n{len(unresolved)} skipped paths missing from brighteyes:\n"
        + "\n".join(unresolved)
    )


def check_retired_cases(inventory: set[str], cases: list[Case]) -> None:
    """Require each retired case to be unregistered and to name an original definition.

    A retired case is keyed `old[label]`, as the equivalence tests name it,
    and belongs to a name that keeps other cases.
    """
    registered = {f"{case.old}[{case.label}]" for case in cases}
    assert not registered & retired_cases.keys(), "retired cases still registered"
    stale = sorted(
        _top_level(key.partition("[")[0] for key in retired_cases) - inventory
    )
    assert not stale, f"{len(stale)} retired cases name nothing:\n" + "\n".join(stale)


def test_every_public_name_is_covered() -> None:
    """Give each original definition coverage or an explicit removal reason."""
    check_inventory(public_names(), ALL_CASES, ALL_SKIPPED)


def test_retired_cases_are_gone() -> None:
    """Keep each retired case out of the cases and tied to an original definition."""
    check_retired_cases(public_names(), ALL_CASES)


def test_retired_case_cannot_remain(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a retired case that is still registered."""
    monkeypatch.setattr(
        "tests.equivalence.test_inventory.retired_cases",
        {"sample.old:name[label]": "the original raises"},
    )
    case = Case("sample.old:name", lambda target: target(), "label")
    with pytest.raises(AssertionError, match="retired cases still registered"):
        check_retired_cases({"sample.old:name"}, [case])


def test_removed_name_cannot_remain_in_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a removed name that still registers an equivalence case."""
    monkeypatch.setattr(
        "tests.equivalence.test_inventory.removed",
        {"sample.old:removed": "removed from imaging"},
    )
    case = Case("sample.old:removed", lambda target: target())
    with pytest.raises(AssertionError, match="removed names still registered"):
        check_inventory({"sample.old:removed"}, [case], {})


def test_unregistered_public_name_fails() -> None:
    """Report a retained original definition without an equivalence case."""
    with pytest.raises(AssertionError, match="names have no case"):
        check_inventory({"sample.old:uncovered"}, [], {})


def test_retired_name_counts_as_covered(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept a retired name without cases, as a removed name is accepted."""
    monkeypatch.setattr("tests.equivalence.test_inventory.removed", {})
    monkeypatch.setattr(
        "tests.equivalence.test_inventory.retired",
        {"sample.old:rewritten": "arithmetic changed in phase 3"},
    )
    check_inventory({"sample.old:rewritten"}, [], {})


def test_retired_name_cannot_keep_cases(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject a retired name that still registers an equivalence case."""
    monkeypatch.setattr(
        "tests.equivalence.test_inventory.retired",
        {"sample.old:rewritten": "arithmetic changed in phase 3"},
    )
    case = Case("sample.old:rewritten", lambda target: target())
    with pytest.raises(AssertionError, match="retired names still registered"):
        check_inventory({"sample.old:rewritten"}, [case], {})
