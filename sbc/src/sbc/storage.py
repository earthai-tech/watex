"""Write the surveys and the results of watex in a project file.

A project can come from someone else, so nothing here can run code:
only the classes of ``_CLASSES`` are made again, from plain values.
"""

from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np
import pandas as pd

import watex as wx
from watex.interpretation._block import Known, Sheet
from watex.interpretation._kriging import Fit
from watex.survey import (
    ElectricalSurvey,
    Shot,
    SpectralSurvey,
    SpreadSpectrumSurvey,
)

_CLASSES = {
    c.__name__: c
    for c in (
        *(ElectricalSurvey, SpectralSurvey, SpreadSpectrumSurvey),
        *(Shot, wx.Mesh2D, wx.ERT, wx.IP, wx.SIP, wx.SSIP),
        *(wx.ERT3D, wx.IP3D, wx.GroundBlock),
    )
}
# Tuples whose values have names.
_NAMED = {c.__name__: c for c in (Sheet, Known, Fit)}
# What only the calculation needs. It is large, or made of functions.
_LEFT = {
    *("_solver", "_error", "_fit_history", "blocks_"),
    *("processor_", "sections_"),
}
_PLAIN = (str, bool, int, float, type(None))


class StorageError(Exception):
    """An object that can not be written or read."""


def pack(value: Any) -> Any:
    """Return what JSON can hold."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return {"!": "float", "is": repr(value)}
    if isinstance(value, _PLAIN):
        return value
    if isinstance(value, pd.Timestamp):
        return {"!": "date", "is": value.isoformat()}
    if isinstance(value, np.ndarray):
        return _pack_array(value)
    if isinstance(value, pd.DataFrame):
        return {
            "!": "table",
            "names": [pack(name) for name in value],
            "columns": [_pack_column(value[c]) for c in value],
            "rows": len(value),
        }
    if isinstance(value, wx.SectionSettings):
        return {"!": "settings", "is": pack(value.to_dict())}
    name = type(value).__name__
    if _NAMED.get(name) is type(value):
        return {"!": name, "is": [pack(one) for one in value]}
    if isinstance(value, (list, tuple)):
        return [pack(one) for one in value]
    if isinstance(value, dict):
        return {
            "!": "dict",
            "is": [[pack(k), pack(v)] for k, v in value.items()],
        }
    if _CLASSES.get(name) is type(value):
        return {
            "!": name,
            "is": {
                key: pack(one)
                for key, one in vars(value).items()
                if key not in _LEFT
            },
        }
    raise StorageError(f"{name} can not be written")


def unpack(saved: Any) -> Any:
    """Return what :func:`pack` was given. Tuples become lists."""
    if isinstance(saved, list):
        return [unpack(one) for one in saved]
    if not isinstance(saved, dict):
        return saved
    kind = saved["!"]
    if kind == "float":
        return float(saved["is"])
    if kind == "date":
        return pd.Timestamp(saved["is"])
    if kind == "array":
        return _unpack_array(saved)
    if kind == "table":
        columns = [unpack(c) for c in saved["columns"]]
        table = pd.DataFrame(
            dict(enumerate(columns)), index=range(saved["rows"])
        )
        return table.set_axis(
            [unpack(name) for name in saved["names"]], axis=1
        )
    if kind == "dict":
        return {unpack(k): unpack(v) for k, v in saved["is"]}
    if kind == "settings":
        return wx.SectionSettings.make(unpack(saved["is"]))
    if kind in _NAMED:
        return _NAMED[kind](*(unpack(one) for one in saved["is"]))
    if kind not in _CLASSES:
        raise StorageError(f"{kind!r} is not known")
    cls = _CLASSES[kind]
    out = object.__new__(cls)
    for key, one in saved["is"].items():
        # Also for a class that does not let its values change.
        object.__setattr__(out, key, unpack(one))
    return out


def _pack_column(column: pd.Series) -> Any:
    if column.dtype.kind in "biuf":
        return _pack_array(column.to_numpy())
    return [None if pd.isna(v) else pack(v) for v in column.tolist()]


def _pack_array(values: np.ndarray) -> dict[str, Any]:
    if values.dtype.kind not in "biufc":
        raise StorageError(f"Values of type {values.dtype}")
    if values.dtype.kind == "c":
        # The recordings are not known to more than seven digits.
        values = values.astype("<c8")
    values = values.astype(values.dtype.newbyteorder("<"))
    raw = zlib.compress(values.tobytes(), 1)
    return {
        "!": "array",
        "type": values.dtype.str,
        "shape": list(values.shape),
        "is": base64.b64encode(raw).decode("ascii"),
    }


def _unpack_array(saved: dict[str, Any]) -> np.ndarray:
    kind = np.dtype(saved["type"])
    if kind.kind not in "biufc":
        raise StorageError(f"Values of type {kind}")
    raw = zlib.decompress(base64.b64decode(saved["is"]))
    out = np.frombuffer(raw, kind).reshape(saved["shape"])
    if kind.kind == "c":
        return out.astype(complex)
    return out.astype(kind.newbyteorder("="))
