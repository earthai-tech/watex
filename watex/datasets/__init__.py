"""Field datasets, ready to use in examples and tests.

Mara is a river of Kenya, Hongliu is in China, and the others are in
Ivory Coast. All but Mara come from WATex 0.x with the same values.
Only the names of columns and strata changed.
"""

from __future__ import annotations

from typing import Any

from ._loaders import (
    load_bagoue,
    load_boundiali,
    load_gbalo,
    load_hongliu,
    load_mara,
    load_mara_samples,
    load_semien,
    load_tankesse,
)

__all__ = [
    "load_bagoue",
    "load_boundiali",
    "load_gbalo",
    "load_hongliu",
    "load_mara",
    "load_mara_samples",
    "load_semien",
    "load_tankesse",
]


def __getattr__(name: str) -> Any:
    from ..compat.legacy import find_old_name

    return find_old_name(__name__, name)
