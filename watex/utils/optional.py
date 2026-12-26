"""Optional packages."""

from __future__ import annotations

import importlib
from types import ModuleType

from ..exceptions import DependencyError

__all__ = ["import_optional"]

# Packages installed by a WATex extra, for example ``pip install
# watex[geo]``.
_EXTRAS = {
    "discretize": "simpeg",
    "pyarrow": "maps",
    "pygimli": "pygimli",
    "pyproj": "geo",
    "simpeg": "simpeg",
}


def import_optional(name: str, *, purpose: str) -> ModuleType:
    """Import a package, or explain how to install it."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        root = name.partition(".")[0]
        if error.name != root:
            # The package is there, but one of its own imports failed.
            raise
        extra = _EXTRAS.get(root)
        target = f'"watex[{extra}]"' if extra else root
        raise DependencyError(
            f"{purpose} needs the package {root!r}. "
            f"Install it with: pip install {target}"
        ) from error
