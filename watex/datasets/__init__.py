"""Field datasets, ready to use in examples and tests.

Hongliu is in China, the others in Ivory Coast. They come from WATex
0.x with the same values. Only the names of columns and strata changed.
"""

from ._loaders import (
    load_bagoue,
    load_boundiali,
    load_gbalo,
    load_hongliu,
    load_semien,
    load_tankesse,
)

__all__ = [
    "load_bagoue",
    "load_boundiali",
    "load_gbalo",
    "load_hongliu",
    "load_semien",
    "load_tankesse",
]
