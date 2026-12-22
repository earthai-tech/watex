"""What the tables show and export for each kind of item."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import calculations
from .project import Item, LayerModel, Line, Profile, Sounding

LAYER_TITLES = {
    "resistivity": "Resistivity",
    "thickness": "Thickness",
    "depth": "Depth",
    "interval": "Resistivity, 95%",
    "interval_h": "Thickness, 95%",
}
_UNITS = {
    "resistance": "ohm",
    "resistivity": "ohm.m",
    "chargeability": "mV/V",
    "phase": "mrad",
    "phase_error": "mrad",
}


def measurements(
    item: Item | None,
) -> tuple[dict[str, str], tuple[str, ...], pd.DataFrame]:
    """Return the titles, the columns to edit, and the values."""
    if isinstance(item, Sounding):
        return _of_sounding(item)
    if isinstance(item, Profile):
        titles = {
            "use": "Use",
            "station": "Station (m)",
            "resistivity": "Resistivity (ohm.m)",
        }
        others = [c for c in item.data if c not in titles]
        titles |= {c: c.capitalize() for c in others}
        editable = ("use", "station", "resistivity")
        return titles, editable, item.data
    if isinstance(item, Line):
        return _of_line(item)
    return {}, (), pd.DataFrame()


def _of_sounding(item: Sounding):
    titles = {
        "use": "Use",
        "ab2": "AB/2 (m)",
        "mn2": "MN/2 (m)",
        "resistivity": "Resistivity (ohm.m)",
        "calculated": "Calculated (ohm.m)",
        "difference": "Difference (%)",
    }
    data = item.data.copy()
    data["calculated"] = (
        np.nan
        if item.model is None
        else calculations.calculated(item, item.model)
    )
    ratio = data["calculated"] / data["resistivity"]
    data["difference"] = 100 * (ratio - 1)
    return titles, ("use", "ab2", "mn2", "resistivity"), data


def _of_line(item: Line):
    data = item.survey.to_frame()
    titles = {"use": "Use", **{c: _title(c) for c in data}}
    data["use"] = item.use
    found = item.result
    # watex can leave out measurements that repeat others.
    if found is not None and found.n_data_ == item.use.sum():
        titles["calculated"] = "Calculated (ohm.m)"
        titles["weight"] = "Weight"
        for name, values in (
            ("calculated", found.predicted_),
            ("weight", found.weight_),
        ):
            data[name] = np.nan
            data.loc[item.use, name] = values
    return titles, ("use",), data


def layer_table(model: LayerModel | None) -> pd.DataFrame:
    """Return the layers as the table of the window shows them."""
    if model is None:
        return pd.DataFrame(columns=list(LAYER_TITLES))
    table = _layers(model).assign(interval="", interval_h="")
    if model.table is not None:
        for column, name in (
            ("interval", "resistivity"),
            ("interval_h", "thickness"),
        ):
            table[column] = [
                "" if pd.isna(low) else f"{low:.3g} to {high:.3g}"
                for low, high in zip(
                    model.table[f"{name}_low"],
                    model.table[f"{name}_high"],
                    strict=True,
                )
            ]
    return table


def _layers(model: LayerModel) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "resistivity": model.resistivity,
            "thickness": np.append(model.thickness, np.nan),
            "depth": np.append(model.depth, np.nan),
        }
    )


def result_table(item: Item) -> pd.DataFrame:
    """Return the result of an item, to export it."""
    if isinstance(item, Sounding):
        table = _layers(item.model)
        table.insert(0, "layer", range(1, len(table) + 1))
        if item.model.table is not None:
            for name, values in item.model.table.items():
                if name not in table:
                    table[name] = values.to_numpy()
        return table
    if isinstance(item, Profile):
        return item.result.to_frame()
    return item.result.section_


def _title(name: str) -> str:
    if name in tuple("abmn"):
        return f"{name.upper()} (m)"
    text = name.replace("_", " ").capitalize()
    return f"{text} ({_UNITS[name]})" if name in _UNITS else text


def reading_notes(items: list[Item]) -> list[str]:
    """Return what watex decided when it read a line."""
    return [
        note
        for item in items
        if isinstance(item, Line)
        for note in item.survey.log
    ]


HELP = """\
<p><b>1. Open your data.</b> File &gt; Open data reads soundings \
and profiles (CSV, text, Excel), and ERT and IP lines (Res2dinv \
.dat, WDA, or a table of electrodes). You can also drop files \
here.</p>
<p><b>2. Check the measurements.</b> Untick "Use" to leave a bad \
one out.</p>
<p><b>3. Press Invert (F5).</b> The settings are on the right. Stop \
works at the next step.</p>
<p><b>4. Change the layers of a sounding.</b> On the graph of the \
layers, drag a vertical side to change a resistivity and a horizontal \
one to change a depth. Click with the right button to split or delete \
a layer. The table of the layers does the same. Undo goes back.</p>
<p><b>5. Press Equivalent</b> to see other layers that explain the \
sounding almost as well.</p>
<p><b>6. Press Section</b> to see several soundings side by side.</p>
"""
