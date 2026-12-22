"""Shared by the tests and the examples of the code and the pages."""

from importlib.util import find_spec

import matplotlib.pyplot as plt
import pytest

from watex.pipeline import _plugins

# These pages need optional packages. The job "solvers" runs them.
collect_ignore = []
if find_spec("pygimli") is None or find_spec("simpeg") is None:
    collect_ignore += [
        "docs/source/user_guide/planning/solvers.rst",
        "docs/source/user_guide/planning/solvers_precision.rst",
    ]


@pytest.fixture(autouse=True)
def no_plugin_left(monkeypatch):
    """Forget the plug-ins that another test or example registered."""
    monkeypatch.setattr(_plugins, "_session", {})


@pytest.fixture(autouse=True)
def no_figure_left():
    """Close the figures, because Matplotlib warns after 20."""
    yield
    plt.close("all")
