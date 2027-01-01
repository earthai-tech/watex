"""Rules that hold for the whole package."""

import ast
import importlib
import inspect
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import watex

ROOT = Path(watex.__file__).parent

# A module may import only from lower layers, or from its own part.
LAYERS = {
    "exceptions": 1,
    "compat": 2,
    "backends": 2,
    "decorators": 2,
    "api": 3,
    "utils": 3,
    "base": 4,
    "plotting": 4,
    "survey": 5,
    "mesh": 5,
    "io": 6,
    "datasets": 6,
    "forward": 6,
    "processing": 6,
    "inversion": 6,
    "geophysics": 7,
    "hydrogeology": 7,
    "hydrology": 7,
    "interpretation": 7,
    "blasting": 7,
    "learning": 7,
    "petrophysics": 7,
    "uncertainty": 7,
    "water": 7,
    "treatment": 7,
    "model_selection": 7,
    "statistics": 7,
    "boreholes": 8,
    "supply": 8,
    "iot": 8,
    "pipeline": 8,
    "exchange": 9,
    "workflows": 9,
    "methods": 9,
    "cli": 10,
    "__main__": 11,
}
# ``utils`` uses the type names of ``api``, never the opposite. A mesh
# is made for a survey, and the processing reads the files. A
# treatment uses the limits of a water, never the opposite.
SAME_LAYER = {
    ("utils", "api"),
    ("mesh", "survey"),
    ("processing", "io"),
    ("treatment", "water"),
}
# ``requires`` loads its helper only when the decorated function runs.
# The names of 0.3 lead to the methods, also when they are used.
ON_USE = {("decorators", "utils"), ("compat", "geophysics")}

MODULES = [
    m.name for m in pkgutil.walk_packages([str(ROOT)], "watex.")
]


def imports_of(path):
    package = ["watex", *path.relative_to(ROOT).parent.parts]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf8"))):
        if isinstance(node, ast.Import):
            targets = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = (
                package[: len(package) - node.level + 1]
                if node.level
                else []
            )
            targets = [".".join([*base, *filter(None, [node.module])])]
        else:
            continue
        for target in targets:
            parts = target.split(".")
            if parts[0] == "watex" and len(parts) > 1:
                yield parts[1]


def test_import_direction():
    wrong = []
    for path in ROOT.rglob("*.py"):
        part = path.relative_to(ROOT).parts[0].removesuffix(".py")
        if part == "__init__":
            continue
        for target in imports_of(path):
            allowed = (
                target == part
                or LAYERS[target] < LAYERS[part]
                or (part, target) in SAME_LAYER | ON_USE
            )
            if not allowed:
                wrong.append(
                    f"{path.relative_to(ROOT)} imports {target}"
                )
    assert not wrong


@pytest.mark.parametrize("name", MODULES)
def test_public_names_exist_and_are_documented(name):
    module = importlib.import_module(name)
    for public in getattr(module, "__all__", []):
        obj = getattr(module, public)
        if inspect.isclass(obj) or inspect.isfunction(obj):
            assert inspect.getdoc(obj), (
                f"{name}.{public} has no docstring"
            )


def test_lazy_names():
    assert set(watex.__all__) <= set(dir(watex))
    for name in watex.__all__:
        assert getattr(watex, name) is not None
    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        watex.nothing  # noqa: B018


def test_import_is_light_and_has_no_side_effects():
    code = """
import os, sys, warnings, logging
before = (dict(os.environ), list(sys.path), list(warnings.filters),
          list(logging.getLogger().handlers))
import watex
after = (dict(os.environ), list(sys.path), list(warnings.filters),
         list(logging.getLogger().handlers))
assert before == after
heavy = {"numpy", "pandas", "sklearn", "matplotlib", "scipy"}
heavy &= set(sys.modules)
assert not heavy, heavy
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, cwd=ROOT.parent
    )


def test_each_method_has_a_good_reference():
    """One bad reference stops `show_methods` for everybody."""
    for name in watex._PUBLIC:
        getattr(watex, name)
    table = watex.show_methods()
    assert {"iot.water_watch", "supply.service_cost"} <= set(
        table["name"]
    )
    for name in table["name"][table["doi"] != ""]:
        assert "doi.org/10." in watex.cite(name)


def test_each_public_name_is_in_the_api_reference():
    page = ROOT.parent / "docs/source/api/index.rst"
    if not page.exists():
        pytest.skip("The documentation is not here")
    lines = page.read_text(encoding="utf8").splitlines()
    listed = {line.strip().split(".")[-1] for line in lines}
    assert not set(watex._PUBLIC) - listed
