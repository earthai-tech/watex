"""Shared helpers. Import from the submodule that holds them."""

from __future__ import annotations

from typing import Any


def __getattr__(name: str) -> Any:
    from ..compat.legacy import find_old_name

    return find_old_name(__name__, name)
