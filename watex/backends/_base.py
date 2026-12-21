from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from numpy.typing import NDArray

__all__ = ["Backend"]


@dataclass(frozen=True)
class Backend:
    """An array library.

    Attributes
    ----------
    name : str
        Name given by the user.
    xp : module
        Module with the NumPy functions, such as ``xp.exp``.
    asarray : callable
        Convert input to a double precision array of this library.
    to_numpy : callable
        Convert an array of this library to NumPy.
    """

    name: str
    xp: Any
    asarray: Callable[[Any], Any]
    to_numpy: Callable[[Any], NDArray]
