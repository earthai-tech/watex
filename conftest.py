"""Shared by the tests and the examples of the code and the pages."""

import shutil
from importlib.util import find_spec
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from watex.pipeline import _plugins

# These pages need optional packages. The job "solvers" runs them.
collect_ignore = []
if find_spec("pygimli") is None or find_spec("simpeg") is None:
    collect_ignore += [
        "docs/source/getting_started/other_programs.rst",
        "docs/source/user_guide/planning/solvers.rst",
        "docs/source/user_guide/planning/solvers_precision.rst",
    ]

# The field files of these tutorials are not public.
collect_ignore_glob = []
for _name in ("agnibilekrou", "chaling"):
    _pages = f"docs/source/user_guide/tutorials/{_name}"
    if not (Path(__file__).parent / _pages / "data").is_dir():
        collect_ignore_glob += [f"{_pages}/*.rst"]


@pytest.fixture(autouse=True)
def no_plugin_left(monkeypatch):
    """Forget the plug-ins that another test or example registered."""
    monkeypatch.setattr(_plugins, "_session", {})


@pytest.fixture(autouse=True)
def no_figure_left():
    """Close the figures, because Matplotlib warns after 20."""
    yield
    plt.close("all")


@pytest.fixture(autouse=True)
def folder_of_the_page(request, tmp_path, monkeypatch):
    """Run a page in its own folder, with its files if it has some."""
    page = request.node.path
    if page.suffix == ".rst":
        files = page.parent / "data"
        kinds = {
            "boreholes",
            "hydrogeology",
            "rivers",
            "tutorials",
        }
        if kinds & set(page.parts) and files.is_dir():
            shutil.copytree(files, tmp_path, dirs_exist_ok=True)
        monkeypatch.chdir(tmp_path)
