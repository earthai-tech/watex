"""One result container for every method."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd

from .options import get_options

__all__ = ["Result"]


class Result(Mapping):
    """Named values with their units. Read-only.

    Parameters
    ----------
    kind : str
        What the result describes, for example ``"Vertical sounding"``.
    values : mapping
        Result names and values: numbers, text or one-dimensional
        arrays.
    units : mapping, optional
        SI unit of each value. Names without a unit can be left out.
    metadata : mapping, optional
        How the result was obtained: method, options, notes.

    Examples
    --------
    >>> from watex.api import Result
    >>> r = Result("Demo", {"depth": 12.5}, units={"depth": "m"})
    >>> r.depth
    12.5
    >>> print(r)
    Demo
      depth  12.5 m
    """

    def __init__(
        self,
        kind: str,
        values: Mapping[str, Any],
        *,
        units: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> None:
        units = dict(units or {})
        unknown = set(units) - set(values)
        if unknown:
            raise ValueError(
                f"Units given for unknown values: {sorted(unknown)}"
            )
        self.kind = kind
        self._values = {name: _frozen(v) for name, v in values.items()}
        self.units = MappingProxyType(units)
        self.metadata = MappingProxyType(dict(metadata or {}))

    def __getitem__(self, name: str) -> Any:
        return self._values[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __getattr__(self, name: str) -> Any:
        # Private names must fail normally, or copy and pickle would
        # recurse.
        if not name.startswith("_") and name in self._values:
            return self._values[name]
        raise AttributeError(
            f"{type(self).__name__} has no value {name!r}"
        )

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *self._values})

    def __reduce__(self):
        args = (
            self.kind,
            self._values,
            dict(self.units),
            dict(self.metadata),
        )
        return _rebuild, args

    def to_dict(self) -> dict[str, Any]:
        """Return the values as a plain dictionary."""
        return dict(self._values)

    def to_frame(self) -> pd.DataFrame:
        """Return one row per value: name, item, value and unit.

        Arrays take one row per item, numbered from 1.
        """
        rows = []
        for name, value in self._values.items():
            unit = self.units.get(name, "")
            if isinstance(value, np.ndarray):
                rows += [
                    (name, i, v, unit)
                    for i, v in enumerate(value.flat, 1)
                ]
            else:
                rows.append((name, 1, value, unit))
        return pd.DataFrame(
            rows, columns=["name", "item", "value", "unit"]
        )

    def __repr__(self) -> str:
        width = max(map(len, self._values), default=0)
        lines = [self.kind]
        for name, value in self._values.items():
            unit = self.units.get(name, "")
            lines.append(
                f"  {name:<{width}}  {_text(value)} {unit}".rstrip()
            )
        lines += [
            f"  ({name}: {value})"
            for name, value in self.metadata.items()
        ]
        return "\n".join(lines)


def _rebuild(kind, values, units, metadata) -> Result:
    return Result(kind, values, units=units, metadata=metadata)


def _frozen(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple, np.ndarray, pd.Series)):
        value = np.array(value)
        value.flags.writeable = False
    return value


def _text(value: Any) -> str:
    digits = get_options()["precision"]
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    if isinstance(value, np.ndarray):
        shown = [_text(v) for v in value.ravel()[:8].tolist()]
        return ", ".join(shown) + (", ..." if value.size > 8 else "")
    return str(value)
