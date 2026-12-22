"""Place of the methods in WATex 0.3. Import them from ``watex``."""

from __future__ import annotations

from typing import Any

__all__: list[str] = []


def __getattr__(name: str) -> Any:
    from .compat.legacy import find_old_name

    return find_old_name(__name__, name)
