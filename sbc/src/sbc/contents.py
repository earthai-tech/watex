"""What the tables show and export for each kind of item."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import Delaunay

import watex as wx
from watex.processing._common import EDITABLE
from watex.survey import ElectricalSurvey
from watex.survey._operation import OPERATION

from . import __version__, calculations
from .help import SETTINGS
from .interpretation import read_item, sheets
from .project import (
    Fence,
    FieldMap,
    Item,
    LayerModel,
    Line,
    Profile,
    Sounding,
)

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
    **{name: unit for name, unit in OPERATION.items() if unit},
}


_MAP_UNITS = {
    "voltage": "mV",
    "current": "A",
    "potential": "mV",
    **dict.fromkeys(
        (
            *("line", "station", "easting", "northing", "elevation"),
            *("weathered", "bedrock", "depth", "static_level"),
            *("pump_depth", "inflow_top", "inflow_bottom"),
        ),
        "m",
    ),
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
    if isinstance(item, FieldMap):
        titles = {"use": "Use"}
        titles |= {
            c: quantity_title(c) for c in item.data if c != "use"
        }
        return titles, ("use",), item.data
    if isinstance(item, Fence):
        titles = {
            "use": "Use",
            "line": "Line",
            "easting": "Easting (m)",
            "northing": "Northing (m)",
        }
        return titles, ("use", "easting", "northing"), item.data
    return {}, (), pd.DataFrame()


def quantity_title(name: str) -> str:
    """Return the name of a column of a map, with its unit."""
    if name in _MAP_UNITS:
        text = name.replace("_", " ").capitalize()
        return f"{text} ({_MAP_UNITS[name]})"
    return _title(name)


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
    editable = ("use",)
    if isinstance(item.data, ElectricalSurvey):
        editable += tuple(c for c in EDITABLE if c in data)
    return titles, editable, data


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
    if isinstance(item, FieldMap):
        return item.used()
    if isinstance(item, Fence):
        if item.shown == "bodies" and read_item(item) is not None:
            return sheets(item)["Boreholes"]
        return item.result.block_.to_frame()
    table = item.result.section_
    if hasattr(item.result, "phases_"):
        phases = item.result.phases_
        names = [f"phase_{float(f):.4g}_Hz" for f in phases]
        table = table.join(phases.set_axis(names, axis=1))
    # The blocks go deeper than the measurements see.
    return table.assign(in_figure=_in_figure(item, table))


#: Formats of a map, beside the usual tables.
MAP_FORMATS = {
    ".xyz": "Geosoft table (*.xyz)",
    ".grd": "Geosoft grid (*.grd)",
    ".shp": "ArcGIS shapefile (*.shp)",
    ".asc": "ArcGIS grid (*.asc)",
    ".geojson": "GeoJSON (*.geojson)",
}


def export_map(item: FieldMap, path: Path) -> None:
    """Write the measurements, or the grid of what the map shows."""
    table = item.used()
    if path.suffix.lower() in (".grd", ".asc"):
        wx.make_grid(table, item.quantity).save(path)
    else:
        wx.export_map(table, path)


def _in_figure(line: Line, table: pd.DataFrame) -> np.ndarray:
    """Tell which blocks are in the zone that the figure draws."""
    place = line.result.survey_.pseudo_position()
    x = place["x"].to_numpy()
    top = [[x.min(), 0.0], [x.max(), 0.0]]
    zone = np.vstack([top, np.column_stack([x, place["depth"]])])
    return Delaunay(zone).find_simplex(table[["x", "depth"]]) >= 0


def method_table(item: Item) -> pd.DataFrame:
    """Return how a result was found, for the report."""
    rows: list[tuple[str, Any]] = [("Name", item.name)]
    if isinstance(item, Line):
        rows += _line_method(item)
    else:
        used, every = len(item.used()), len(item.data)
        rows.append(("Measurements", f"{used} of {every}"))
    if isinstance(item, Sounding):
        model = item.model
        by_hand = model.table is None
        rows += [
            ("Calculation", "VES"),
            ("Array", item.array),
            ("Layers", model.n_layers),
            ("Layers changed by hand", "yes" if by_hand else "no"),
            ("RMS (%)", round(calculations.misfit(item, model), 2)),
        ]
    elif isinstance(item, Profile):
        rows += [("Calculation", "ERP"), *_options(item.result)]
    elif isinstance(item, Fence):
        rows = [
            ("Name", item.name),
            ("Lines", item.result.n_lines_),
            ("Measurements", item.result.n_data_),
            ("Calculation", type(item.result).__name__),
            *_options(item.result),
            ("Iterations done", item.result.n_iter_),
            ("RMS (%)", round(item.result.misfit_, 2)),
        ]
        if read_item(item) is not None:
            rows += _body_limits(item)
    rows += [
        ("SBC", __version__),
        ("watex", wx.__version__),
        ("Date of the export", date.today().isoformat()),
    ]
    return pd.DataFrame(rows, columns=["what", "value"])


def _body_limits(item: Fence) -> list[tuple[str, Any]]:
    return [
        (SETTINGS[topic][0], value)
        for topic, value in (
            ("least_resistivity", item.least_resistivity),
            ("most_resistivity", item.most_resistivity),
            ("least_ip", item.least_ip),
            ("most_ip", item.most_ip),
            ("density", item.density),
            ("dip", item.dip),
        )
        if value is not None
    ]


def describe_arrays(survey) -> str:
    """Return the names of the electrode arrays of a line."""
    names = [*survey.arrays]
    text = ", ".join(names)
    return text[0].upper() + text[1:]


_TARGETS = {
    "both": "low and high resistivity",
    "low": "low resistivity",
    "high": "high resistivity",
}


def _line_method(line: Line) -> list[tuple[str, Any]]:
    result, survey = line.result, line.result.survey_
    x = np.sort(survey.electrodes["x"].to_numpy())
    height = survey.topography["elevation"]
    flat = np.ptp(height) == 0
    rows = [
        ("Measurements", f"{len(survey)} of {len(line.survey)}"),
        ("Array", describe_arrays(survey)),
        ("Electrodes", len(x)),
        ("First and last electrode (m)", f"{x[0]:g} to {x[-1]:g}"),
        ("Electrode spacing (m)", float(np.median(np.diff(x)))),
        (
            "Topography (m)",
            "flat"
            if flat
            else f"{height.min():g} to {height.max():g}",
        ),
        ("Calculation", type(result).__name__),
        *_options(result),
        *_settings(result),
        ("Iterations done", result.n_iter_),
        ("RMS (%)", round(result.misfit_, 2)),
    ]
    for name, title in (
        ("ip_misfit_", "Misfit of the polarization"),
        ("phase_misfit_", "Misfit of the phase (mrad)"),
    ):
        if hasattr(result, name):
            rows.append(
                (title, round(float(getattr(result, name)), 2))
            )
    if line.shows_madf:
        found = line.find_unusual()
        rows += [
            (f"MADF: {SETTINGS[f'madf_{name}'][0].lower()}", value)
            for name, value in (
                ("target", _TARGETS[line.madf_target]),
                ("share", f"{line.madf_share:.0%}"),
                ("over", round(found.threshold_, 2)),
            )
        ]
    return rows


def _options(result: Any) -> list[tuple[str, Any]]:
    """Return the settings, as the window names them."""
    rows = []
    for name, value in result.get_params().items():
        if name not in SETTINGS:
            continue
        if value is None:
            value = "automatic"
        elif isinstance(value, bool):
            value = "yes" if value else "no"
        elif name == "error":
            value = f"{100 * value:g}%"
        elif isinstance(value, dict):
            value = "; ".join(f"{k:g} {v}" for k, v in value.items())
        rows.append((SETTINGS[name][0], value))
    return rows


def _settings(result: Any) -> list[tuple[str, Any]]:
    """Return the finer settings that are not the usual ones."""
    chosen = getattr(result, "settings_", None)
    rows = []
    for name, value in chosen.to_dict().items() if chosen else ():
        if name == "zones":
            for zone in value:
                place = (
                    f"corners {zone['corners']}"
                    if zone["corners"]
                    else "{:g} to {:g} m, ".format(*zone["x"])
                    + "{:g} to {:g} m deep".format(*zone["depth"])
                )
                text = f"{zone['resistivity']:g} ohm.m, {place}"
                if zone.get("polarization") is not None:
                    text += f", IP {zone['polarization']:g}"
                rows.append((SETTINGS[name][0], text))
            continue
        if name == "boreholes":
            text = "; ".join(
                f"{x:g} m, {d:g} m deep" for x, d in value
            )
            rows.append((SETTINGS["rock"][0], text))
            continue
        if name == "borders":
            value = "; ".join(
                " ".join(f"({x:g}, {d:g})" for x, d in line)
                for line in value
            )
        elif isinstance(value, tuple):
            value = " ".join(f"{v:g}" for v in value)
        rows.append((SETTINGS[name][0], value))
    return rows


#: Formats of a section, beside the usual tables.
LINE_FORMATS = {".dat": "Points for Surfer (*.dat)"}


def export_points(item: Line, path: Path) -> None:
    """Write x, the height and the values, separated by spaces.

    Only the blocks of the figure are written. Without hills, the
    height is minus the depth, as in the files of RES2DINV.
    """
    table = result_table(item)
    table = table[table["in_figure"]]
    height = table["elevation"]
    if not item.has_hills:
        height = -table["depth"]
    out = pd.DataFrame({"x": table["x"], "z": height})
    out["resistivity"] = table["resistivity"]
    # In mS/m, the usual unit.
    out["conductivity"] = 1000 / table["resistivity"]
    for name in ("chargeability", "phase"):
        if name in table:
            out[name] = table[name]
    out.to_csv(path, sep=" ", index=False, float_format="%.5g")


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
        if isinstance(item, (Line, FieldMap))
        for note in item.notes
    ]
