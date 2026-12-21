"""WATex: hydrogeophysics and groundwater exploration.

Public names are loaded on first use, so ``import watex`` stays fast.
"""

from __future__ import annotations

import importlib
from typing import Any

__version__ = "2.0.0.dev0"

# Public name: submodule that defines it.
_PUBLIC = {
    "cite": "api.registry",
    "get_options": "api.options",
    "option_context": "api.options",
    "set_options": "api.options",
    "show_methods": "api.registry",
}

__all__ = ["__version__", *_PUBLIC]


def __getattr__(name: str) -> Any:
    if name not in _PUBLIC:
        raise AttributeError(f"module 'watex' has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{_PUBLIC[name]}", __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_PUBLIC})
