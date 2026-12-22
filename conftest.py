"""Shared by the tests and the examples of the code and the pages."""

import pytest

from watex.pipeline import _plugins


@pytest.fixture(autouse=True)
def no_plugin_left(monkeypatch):
    """Forget the plug-ins that another test or example registered."""
    monkeypatch.setattr(_plugins, "_session", {})
