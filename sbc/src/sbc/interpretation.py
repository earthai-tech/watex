"""What the layers and the lows can mean, in words and tables."""

from __future__ import annotations

from html import escape
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from watex.geophysics.erp._reading import ProfileInterpretation
from watex.geophysics.ves._reading import (
    SoundingInterpretation,
    interpret,
)
from watex.utils.validation import short

from . import calculations
from .project import Item, LayerModel, Profile, Sounding

_LIMITS = (
    "The names come from the resistivity, for hard rock under a "
    "weathered ground, with limits from south-western Nigeria. A "
    "borehole nearby must confirm them."
)
_MARGINS = "cellpadding='3' cellspacing='0'"

Reading = SoundingInterpretation | ProfileInterpretation


def read_item(item: Item | None) -> Reading | None:
    """Interpret a sounding or a profile that has a result."""
    if isinstance(item, Sounding) and item.model is not None:
        if item.used().empty:
            return None
        return interpret(as_fitted(item), "basement")
    if isinstance(item, Profile) and item.result is not None:
        # A long line takes time, and the window asks often.
        result, drop, found = item._read
        if result is not item.result or drop != item.min_drop:
            found = item.result.interpret(min_drop=item.min_drop)
            item._read = (item.result, item.min_drop, found)
        return found
    return None


def as_fitted(item: Sounding) -> Any:
    """Give the layers of SBC the names that watex reads.

    Layers changed by hand have no interval, so theirs are NaN.
    """
    model: LayerModel = item.model
    n = model.n_layers
    table = model.table
    if table is None:
        names = ("resistivity_low", "resistivity_high")
        table = pd.DataFrame(np.nan, index=range(n), columns=names)
    covariance = model.covariance
    if covariance is None:
        covariance = np.full((2 * n - 1, 2 * n - 1), np.nan)
    return SimpleNamespace(
        resistivity_=model.resistivity,
        thickness_=model.thickness,
        depth_=model.depth,
        layers_=table,
        covariance_=covariance,
        data_=item.used(),
        error=item.error,
        misfit_=calculations.misfit(item, model),
    )


def describe(found: Reading | None) -> str:
    """Return the page of the window, in HTML."""
    if found is None:
        return (
            "<p>Invert a sounding, or find the station of a profile, "
            "to read here what the result can mean.</p>"
        )
    sounding = isinstance(found, SoundingInterpretation)
    if sounding:
        parts = [f"<h3>Ground, {escape(found.curve_type)}</h3>"]
        parts.append(_table(_grounds(found)))
    else:
        count = len(found.anomalies)
        parts = [f"<h3>{_count(count, 'anomaly', 'anomalies')}</h3>"]
        if count:
            parts.append(_table(_lows(found)))
        if len(found.zones) > 1:
            parts.append(f"<h3>{len(found.zones)} zones</h3>")
            parts.append(_table(_zones(found)))
    notes = "".join(f"<li>{escape(n)}</li>" for n in found.notes)
    parts.append(f"<ul>{notes}</ul>")
    if sounding:
        parts.append(f"<p><i>{_LIMITS}</i></p>")
    return "".join(parts)


def sheets(item: Item) -> dict[str, pd.DataFrame]:
    """Return the sheets of the interpretation, for Excel."""
    found = read_item(item)
    if found is None:
        return {}
    notes = list(found.notes)
    if isinstance(found, SoundingInterpretation):
        out = {"Ground": _grounds(found)}
        notes.append(_LIMITS)
    else:
        out = {"Anomalies": _lows(found), "Zones": _zones(found)}
    return out | {"Notes": pd.DataFrame({"Note": notes})}


def _grounds(found: SoundingInterpretation) -> pd.DataFrame:
    rows = found.layers
    return pd.DataFrame(
        {
            "Layer": rows.index,
            "From (m)": [short(v) for v in rows["top"]],
            "To (m)": [
                short(v) if np.isfinite(v) else "and below"
                for v in rows["bottom"]
            ],
            "Resistivity (ohm.m)": [
                short(v) for v in rows["resistivity"]
            ],
            "Ground": rows["ground"],
            "Can also be": rows["also"],
            "Prospect for water": rows["prospect"],
        }
    )


def _lows(found: ProfileInterpretation) -> pd.DataFrame:
    rows = found.anomalies
    return pd.DataFrame(
        {
            "Rank": rows.index,
            "Station (m)": [f"{v:g}" for v in rows["station"]],
            "Resistivity (ohm.m)": [
                short(v) for v in rows["resistivity"]
            ],
            "Times under the background": [
                f"{v:.1f}" for v in rows["contrast"]
            ],
            "Width (m)": [f"{v:g}" for v in rows["power"]],
            "Shape": rows["shape"],
            "Type": rows["type"],
            "Drilling": [
                "possible" if v else "not possible"
                for v in rows["free"]
            ],
        }
    )


def _zones(found: ProfileInterpretation) -> pd.DataFrame:
    rows = found.zones
    return pd.DataFrame(
        {
            "Zone": rows.index,
            "From (m)": [f"{v:g}" for v in rows["start"]],
            "To (m)": [f"{v:g}" for v in rows["end"]],
            "Stations": rows["stations"],
            "Resistivity (ohm.m)": [
                short(v) for v in rows["resistivity"]
            ],
        }
    )


def _table(rows: pd.DataFrame) -> str:
    head = "".join(f"<th align='left'>{escape(c)}</th>" for c in rows)
    body = "".join(
        "<tr>"
        + "".join(f"<td>{escape(str(v))}</td>" for v in row)
        + "</tr>"
        for row in rows.itertuples(index=False)
    )
    return f"<table {_MARGINS}><tr>{head}</tr>{body}</table>"


def _count(number: int, one: str, several: str) -> str:
    return f"{number or 'No'} {one if number < 2 else several}"
