"""Field datasets from Ivory Coast, ready to use in examples and tests.

They come from WATex 0.x with the same values. Only the column names
changed.
"""

from ._loaders import (
    load_bagoue,
    load_boundiali,
    load_gbalo,
    load_semien,
    load_tankesse,
)

__all__ = [
    "load_bagoue",
    "load_boundiali",
    "load_gbalo",
    "load_semien",
    "load_tankesse",
]
