"""Array backends.

Numerical kernels ask for ``get_backend().xp`` instead of importing
NumPy directly, so another array library can be used later without
changing them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from ..exceptions import ValidationError
from ._base import Backend
from ._numpy import numpy_backend

__all__ = [
    "Backend",
    "get_backend",
    "list_backends",
    "register_backend",
    "set_backend",
    "use_backend",
]

_factories: dict[str, Callable[[], Backend]] = {"numpy": numpy_backend}
_loaded: dict[str, Backend] = {}
# The session choice is seen by all threads, a block choice only by its
# own.
_session = "numpy"
_block: ContextVar[str | None] = ContextVar(
    "watex_backend", default=None
)


def _load(name: str) -> Backend:
    if name not in _factories:
        raise ValidationError(
            f"Unknown backend {name!r}. Available: "
            f"{', '.join(list_backends())}."
        )
    if name not in _loaded:
        _loaded[name] = _factories[name]()
    return _loaded[name]


def list_backends() -> list[str]:
    """Return the names of the registered backends."""
    return sorted(_factories)


def register_backend(
    name: str, factory: Callable[[], Backend]
) -> None:
    """Add a backend. ``factory`` runs only at the first use."""
    if name in _factories:
        raise ValidationError(
            f"Backend {name!r} is already registered."
        )
    _factories[name] = factory


def get_backend() -> Backend:
    """Return the active backend."""
    return _load(_block.get() or _session)


def set_backend(name: str) -> None:
    """Choose the backend for the rest of the session."""
    global _session
    _load(name)
    _session = name


@contextmanager
def use_backend(name: str) -> Iterator[Backend]:
    """Choose the backend inside a ``with`` block only."""
    backend = _load(name)
    token = _block.set(name)
    try:
        yield backend
    finally:
        _block.reset(token)
