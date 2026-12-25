"""What the layers and the lows can mean, in words and tables."""

from __future__ import annotations

from html import escape
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from watex import MADF
from watex.exceptions import WatexError
from watex.geophysics.erp._reading import ProfileInterpretation
from watex.geophysics.ves._reading import (
    SoundingInterpretation,
    interpret,
)
from watex.interpretation import TargetBodies
from watex.utils.validation import short

from . import calculations
from .project import (
    Fence,
    Item,
    LayerModel,
    Line,
    Profile,
    Sounding,
)

_LIMITS = (
    "The names come from the resistivity, for hard rock under a "
    "weathered ground, with limits from south-western Nigeria. A "
    "borehole nearby must confirm them."
)
_BODIES = (
    "The calculation makes the sides of a body gradual, so its volume "
    "and its tonnage can be far from the true ones. Graphite, pyrite "
    "and clay are polarized too. Only a borehole gives the depth and "
    "the grade."
)
_UNUSUAL = (
    "An anomaly is only a place that is not like the rest of the "
    "line. MADF does not say what it is: a leak, water, clay, a pipe "
    "or bad measurements. Dig or drill to know."
)
#: On simulated lines, false zones had fewer points than this.
_FEW = 10
_MARGINS = "cellpadding='3' cellspacing='0'"

Reading = (
    SoundingInterpretation
    | ProfileInterpretation
    | TargetBodies
    | MADF
)


def read_item(item: Item | None) -> Reading | None:
    """Interpret an item that has a result."""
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
    if isinstance(item, Fence) and item.bodies is not None:
        # The bodies of another block say nothing about this one.
        if item.bodies_of == item.body_key():
            return item.bodies
    if isinstance(item, Line) and item.shows_madf:
        try:
            return item.find_unusual()
        except WatexError:
            # The figure says why.
            return None
    return None


def plan_boreholes(item: Fence) -> pd.DataFrame:
    """Return a borehole for each body that was measured."""
    found = item.bodies
    holes = found.plan_holes(item.dip)
    return holes[found.bodies_["measured"].reindex(holes.index) >= 0.5]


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


def describe(found: Reading | None, item: Item | None = None) -> str:
    """Return the page of the window, in HTML."""
    if found is None:
        return (
            "<p>Invert a sounding, find the station of a profile, "
            "show the MADF of a line, or find the bodies of lines in "
            "3D, to read here what the result can mean.</p>"
        )
    if isinstance(found, TargetBodies):
        return _describe_bodies(found, item)
    if isinstance(found, MADF):
        return _describe_madf(found)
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
    if isinstance(found, TargetBodies):
        return {
            "Bodies": _bodies(found),
            "Boreholes": _boreholes(plan_boreholes(item)),
            "Notes": pd.DataFrame(
                {"Note": [*body_notes(found), _BODIES]}
            ),
        }
    if isinstance(found, MADF):
        return {
            "Unusual zones": _unusual(found),
            "Notes": pd.DataFrame(
                {"Note": [*madf_notes(found), _UNUSUAL]}
            ),
        }
    notes = list(found.notes)
    if isinstance(found, SoundingInterpretation):
        out = {"Ground": _grounds(found)}
        notes.append(_LIMITS)
    else:
        out = {"Anomalies": _lows(found), "Zones": _zones(found)}
    return out | {"Notes": pd.DataFrame({"Note": notes})}


def _describe_bodies(found: TargetBodies, item: Fence) -> str:
    title = _count(found.n_bodies_, "body", "bodies")
    parts = [f"<h3>{title}</h3>"]
    if found.n_bodies_:
        parts.append(_table(_bodies(found)))
        holes = plan_boreholes(item)
        parts.append("<h3>Boreholes to begin with</h3>")
        parts.append(
            _table(_boreholes(holes))
            if len(holes)
            else "<p>None: no body was really measured.</p>"
        )
    notes = "".join(f"<li>{escape(n)}</li>" for n in body_notes(found))
    parts.append(f"<ul>{notes}</ul><p><i>{_BODIES}</i></p>")
    return "".join(parts)


def _describe_madf(found: MADF) -> str:
    title = _count(found.n_zones_, "unusual zone", "unusual zones")
    parts = [f"<h3>{title}</h3>"]
    if found.n_zones_:
        parts.append(_table(_unusual(found)))
    notes = "".join(f"<li>{escape(n)}</li>" for n in madf_notes(found))
    parts.append(f"<ul>{notes}</ul><p><i>{_UNUSUAL}</i></p>")
    return "".join(parts)


def madf_notes(found: MADF) -> list[str]:
    """Say what to check, with the names of the window."""
    part = found.n_anomalies_ / found.n_points_
    notes = [
        f"{part:.1%} of the blocks are anomalies, with a score over "
        f"{found.threshold_:.2f}."
    ]
    if part > 0.25:
        notes.append(
            "This is too much to be unusual. Reduce the unusual part, "
            "or look for a low or a high resistivity only."
        )
    small = found.zones_.index[found.zones_["points"] < _FEW]
    if len(small):
        names = ", ".join(str(n) for n in small)
        notes.append(
            f"Fewer than {_FEW} blocks, so perhaps not real: zone "
            f"{names}."
        )
    return notes


def _unusual(found: MADF) -> pd.DataFrame:
    rows = found.zones_
    return pd.DataFrame(
        {
            "Zone": rows.index,
            "From (m)": [short(v) for v in rows["x_from"]],
            "To (m)": [short(v) for v in rows["x_to"]],
            "Top (m deep)": rows["depth_from"].round(1),
            "Bottom (m deep)": rows["depth_to"].round(1),
            "Blocks": rows["points"].astype(int),
            "Score": rows["score"].round(2),
            "Resistivity (ohm.m)": [
                short(v) for v in rows["resistivity"]
            ],
            "Times the usual resistivity": rows["ratio"].round(2),
        }
    )


def body_notes(found: TargetBodies) -> list[str]:
    """Return the notes without the names of the Python functions."""
    hint = " Correct it with `boreholes` in `fit`."
    return [note.replace(hint, "") for note in found.fit_log_]


def _bodies(found: TargetBodies) -> pd.DataFrame:
    rows = found.bodies_
    out = pd.DataFrame(
        {
            "Body": rows.index,
            "Volume (m³)": [_large(v) for v in rows["volume"]],
            "Top (m deep)": rows["top"].round(1),
            "Bottom (m deep)": rows["bottom"].round(1),
            "Measured": [f"{v:.0%}" for v in rows["measured"]],
        }
    )
    if "tonnage" in rows:
        out.insert(
            2, "Tonnes of rock", [_large(v) for v in rows["tonnage"]]
        )
    return out


def _boreholes(rows: pd.DataFrame) -> pd.DataFrame:
    names = ["azimuth", "dip", "length", "enter", "leave"]
    whole = rows[names].round().astype(int)
    return pd.DataFrame(
        {
            "Body": rows.index,
            "Easting (m)": rows["easting"].round(1),
            "Northing (m)": rows["northing"].round(1),
            "Elevation (m)": rows["elevation"].round(1),
            "Azimuth (degrees)": whole["azimuth"],
            "Dip (degrees)": whole["dip"],
            "Length (m)": whole["length"],
            "Enters the body (m)": whole["enter"],
            "Leaves the body (m)": whole["leave"],
        }
    )


def _large(value: float) -> str:
    """Write a volume with two digits: it is not better known."""
    return f"{float(f'{value:.2g}'):,.0f}"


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
