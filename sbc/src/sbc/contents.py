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
        columns = {
            "calculated": ("Calculated (ohm.m)", found.predicted_),
            "weight": ("Weight", found.weight_),
        }
        if hasattr(found, "phase_predicted_"):
            columns["phase_calculated"] = (
                "Phase, calculated (mrad)",
                np.median(found.phase_predicted_, axis=1),
            )
        for name, (title, values) in columns.items():
            titles[name] = title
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
    table = item.result.section_
    if hasattr(item.result, "phases_"):
        phases = item.result.phases_
        names = [f"phase_{float(f):.4g}_Hz" for f in phases]
        table = table.join(phases.set_axis(names, axis=1))
    return table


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
        for note in item.notes
    ]
