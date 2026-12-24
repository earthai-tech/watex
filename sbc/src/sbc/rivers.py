"""Stations of a river, and what they calculate. No window here."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

import watex as wx
from watex.exceptions import SurveyError, ValidationError, WatexError
from watex.hydrology._limits import LIMITS
from watex.io._river import find_site
from watex.io._table import read_table
from watex.utils.validation import find_columns

#: Columns of a station, with their titles.
COLUMNS = {
    "date": "Date",
    "flow": "Flow (m3/s)",
    "concentration": "Suspended matter (mg/L)",
    "turbidity": "Turbidity (NTU)",
    "rain": "Rain (mm)",
}
#: What the figure can show, in groups: the method, then its views.
VIEWS = {
    "flux": {
        "series": "Flow, matter and flux",
        "years": "Load of each year",
        "months": "Load of each month",
        "regime": "Water and matter in the year",
        "total": "Load since the start",
        "double": "Matter against water",
        "time": "Part of the time that carries the load",
    },
    "filler": {
        "series": "Missing data",
        "methods": "Missing data: the methods",
        "test": "Missing data: the test",
    },
    "curve": {"": "Turbidity curve"},
    "quality": {
        "limits": "Contaminants and their limits",
        "boxes": "Contaminants of each season",
        "trend": "Trend of the contaminants",
    },
    "lab": {
        "years": "Contaminants carried each year",
        "regime": "Contaminants in the year",
        "series": "Contents used at each date",
    },
}
BUDGET_VIEWS = {
    "years": "Loads of each year",
    "months": "Loads of each month",
    "share": "Part of each station",
    "ring": "Parts as a ring",
    "river": "Branches as wide as their loads",
    "total": "Loads since the start",
    "stored": "What stays between the stations",
}


@dataclass
class RiverResult:
    """What watex found for a station. Each part can be absent."""

    curve: Any = None
    filler: Any = None
    flux: Any = None
    quality: Any = None
    lab: Any = None
    fit_log_: list[str] = field(default_factory=list)


@dataclass
class River:
    """The measurements of one station, with their dates.

    A row that is not in use keeps its flow, but its turbidity and
    its concentration count as missing. ``samples`` has the turbidity
    and the concentration of bottles, and ``contaminants`` the
    analyses of the laboratory.
    """

    kind: ClassVar[str] = "river"

    name: str
    data: pd.DataFrame
    samples: pd.DataFrame | None = None
    contaminants: pd.DataFrame | None = None
    fill: bool = True
    method: str = "auto"
    max_gap: float | None = None
    year_start: int = 1
    members: list[str] = field(default_factory=list)
    shown: str = "data"
    language: str = "en"
    title: str = ""
    notes: list[str] = field(default_factory=list)
    result: RiverResult | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        data = self.data.copy()
        data.attrs = {}
        if "use" not in data:
            data["use"] = True
        self.data = data.reset_index(drop=True)

    @property
    def has_series(self) -> bool:
        return len(self.data) > 0

    def used(self) -> pd.DataFrame:
        """Return the table of watex, without the masked values."""
        table = self.data.drop(columns="use")
        lost = ~self.data["use"].astype(bool)
        for name in ("concentration", "turbidity"):
            if name in table:
                table[name] = table[name].mask(lost)
        return table

    def views(self) -> dict[str, str]:
        """Return the figures that the results allow."""
        out = {"data": "Measurements"} if self.has_series else {}
        for part, names in VIEWS.items():
            if getattr(self.result, part, None) is not None:
                out |= {f"{part}.{v}": t for v, t in names.items()}
        return out

    def view(self) -> str:
        """Return the figure to show, or the nearest possible one."""
        known = self.views()
        if self.shown in known:
            return self.shown
        return next(iter(known), "data")

    def to_dict(self) -> dict[str, Any]:
        return {
            **{name: getattr(self, name) for name in _RIVER},
            **{name: _write(getattr(self, name)) for name in _TABLES},
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> River:
        tables = {name: _read(saved[name]) for name in _TABLES}
        return cls(**{**saved, **tables})


_TABLES = ("data", "samples", "contaminants")
_RIVER = (
    *("name", "fill", "method", "max_gap", "year_start", "members"),
    *("shown", "language", "title", "notes"),
)


@dataclass
class Basin:
    """Stations upstream compared with the one downstream."""

    kind: ClassVar[str] = "basin"

    name: str
    outlet: str = ""
    members: list[str] = field(default_factory=list)
    substance: str = ""
    year_start: int = 1
    shown: str = "years"
    language: str = "en"
    title: str = ""
    result: Any = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _BASIN}

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Basin:
        return cls(**saved)


_BASIN = (
    *("name", "outlet", "members", "substance", "year_start"),
    *("shown", "language", "title"),
)


# Calculations


def study_river(
    river: River, others: list[River] | None = None
) -> RiverResult:
    """Complete the series of a station and find its loads.

    ``others`` are stations that can help in the gaps.
    """
    out = RiverResult()
    if river.contaminants is not None:
        out.quality = wx.SedimentQuality().fit(river.contaminants)
        out.fit_log_ += out.quality.fit_log_
    if not river.has_series:
        return out
    table = _with_matter(river, out)
    data = table
    if river.fill:
        gap = river.max_gap
        out.filler = wx.GapFiller(
            method=river.method,
            max_gap=None if gap is None else f"{gap:g}D",
        ).fit(
            table,
            stations={
                other.name: other.used() for other in others or []
            },
        )
        out.fit_log_ += out.filler.fit_log_
        data = out.filler
    out.flux = wx.SedimentFlux(year_start=river.year_start).fit(data)
    out.fit_log_ += out.flux.fit_log_
    if river.contaminants is not None:
        try:
            out.lab = wx.ContaminantFlux().fit(
                out.flux, river.contaminants
            )
        except SurveyError as error:
            # The flux and the quality are still true.
            out.fit_log_.append(f"No load of contaminants: {error}")
        else:
            out.fit_log_ += out.lab.fit_log_
    out.fit_log_ = [
        # SBC has no box for this option of watex.
        note.replace(" Change it with `flood_flow`.", "")
        for note in dict.fromkeys(out.fit_log_)
    ]
    return out


def _with_matter(river: River, out: RiverResult) -> pd.DataFrame:
    """Give the concentration, from the turbidity if needed."""
    table = river.used()
    if "flow" not in table:
        raise ValidationError(
            f"{river.name} has no flow, so there is no flux. Join the "
            "flow to the file, in a column named flow or débit."
        )
    if "turbidity" in table and river.samples is not None:
        out.curve = wx.TurbidityCurve().fit(river.samples)
        out.fit_log_ += out.curve.fit_log_
        found = out.curve.transform(table)
        if "concentration" in table:
            # A bottle is better than the sensor.
            found["concentration"] = table["concentration"].fillna(
                found["concentration"]
            )
        return found
    if "concentration" not in table:
        raise ValidationError(
            f"{river.name} has a turbidity and no concentration. Read "
            "the samples that have both, with the button on the right."
            if "turbidity" in table
            else f"{river.name} has no concentration of suspended "
            "matter, so there is no flux."
        )
    return table


def compare_stations(
    basin: Basin, rivers: dict[str, River]
) -> list[tuple[Any, Any]]:
    """Return the budget, after the stations that had no result."""
    names = [n for n in basin.members if n != basin.outlet]
    if basin.outlet not in rivers:
        raise ValidationError("Choose the station downstream.")
    if not names:
        raise ValidationError(
            "Choose at least one station upstream of the outlet."
        )
    found, results = [], {}
    for name in (*names, basin.outlet):
        river = rivers[name]
        result = river.result
        if result is None:
            helpers = [rivers[n] for n in river.members if n in rivers]
            result = study_river(river, helpers)
            found.append((river, result))
        part = result.lab if basin.substance else result.flux
        if part is None:
            raise ValidationError(
                f"{name} has no load of {basin.substance}. Read its "
                "contaminants first."
                if basin.substance
                else f"{name} has no flux of suspended matter."
            )
        results[name] = part
    outlet = results.pop(basin.outlet)
    budget = wx.FluxBudget(year_start=basin.year_start).fit(
        outlet,
        results,
        substance=basin.substance or None,
        name=basin.outlet,
    )
    return [*found, (basin, budget)]


def new_basin(rivers: list[River]) -> Basin:
    """Compare stations. The largest flow is probably downstream."""

    def size(river: River) -> float:
        flow = river.data.get("flow", pd.Series(dtype=float)).mean()
        return 0.0 if pd.isna(flow) else float(flow)

    outlet = max(rivers, key=size)
    return Basin(
        "Budget between stations",
        outlet.name,
        [r.name for r in rivers if r is not outlet],
        year_start=outlet.year_start,
        language=outlet.language,
    )


def substances_of(rivers: list[River]) -> list[str]:
    """Return the substances that all these stations have."""
    known = [
        [
            c
            for c in r.contaminants
            if c not in ("date", "start", "end")
        ]
        for r in rivers
        if r.contaminants is not None
    ]
    if not known or len(known) < len(rivers):
        return []
    return [c for c in known[0] if all(c in other for other in known)]


# Tables


def summary(item: River | Basin) -> str:
    """Return the main number, for the status bar."""
    result = item.result
    if isinstance(item, Basin):
        load = _write_load(result.outlet_, result.unit_)
        return f"{load} downstream, {result.status_}"
    if result.flux is None:
        return f"{len(result.quality.substances_)} substances"
    flux = result.flux
    text = _write_load(flux.total_, "t")
    if flux.estimated_ >= 0.5:
        text += f", {flux.estimated_:.0f}% estimated"
    return text


def _write_load(value: float, unit: str) -> str:
    text = f"{value:,.0f}" if value >= 100 else f"{value:.3g}"
    return f"{text.replace(',', ' ')} {unit}"


def tables(item: River | Basin) -> dict[str, pd.DataFrame]:
    """Return all the results, the main one first."""
    result = item.result
    if isinstance(item, Basin):
        return {
            "Stations": result.table_.reset_index(),
            "Years": result.by("year").reset_index(),
            "Months": result.by("month").reset_index(),
            "Series": result.series_,
        }
    out = {}
    if result.flux is not None:
        out["Years"] = result.flux.by("year").reset_index()
        out["Months"] = result.flux.by("month").reset_index()
        out["Series"] = result.flux.series_
    if result.lab is not None:
        out["Contaminants, loads"] = result.lab.table_.reset_index()
        out["Contaminants, years"] = result.lab.by().reset_index()
    if result.quality is not None:
        out["Limits"] = result.quality.table_.reset_index()
        out["Trends"] = result.quality.trends_.reset_index()
    if result.filler is not None:
        out["Test of the methods"] = result.filler.scores_.rename_axis(
            "method"
        ).reset_index()
    return out


def method_rows(item: River | Basin) -> list[tuple[str, Any]]:
    """Return how the result was found, for the report."""
    result = item.result
    if isinstance(item, Basin):
        return [
            ("Name", item.name),
            ("Calculation", "FluxBudget"),
            ("Station downstream", item.outlet),
            ("Stations upstream", ", ".join(result._inputs)),
            ("Compared", item.substance or "suspended matter"),
            ("Common days", result.days_),
            ("First month of the year", item.year_start),
            ("Result", result.status_),
        ]
    rows = [("Name", item.name)]
    if item.has_series:
        used = int(item.data["use"].sum())
        rows.append(("Rows in use", f"{used} of {len(item.data)}"))
    if result.curve is not None:
        rows.append(("Turbidity curve", result.curve.method_))
    if result.filler is not None:
        rows += [
            ("Missing data", result.filler.method_),
            ("Estimated values (%)", round(result.filler.filled_, 1)),
            (
                "Usual error of an estimate",
                "x{:.2f}".format(
                    result.filler.scores_["error_factor"].min()
                ),
            ),
        ]
    if result.flux is not None:
        rows += [
            ("First month of the year", item.year_start),
            ("Time with data (%)", round(result.flux.covered_, 1)),
        ]
    return [*rows, *(("Note", note) for note in result.fit_log_)]


# Files


def read_rivers(path: Path, columns: Any, sheet: Any) -> list[River]:
    """Read one station, or each station of a file."""
    out = []
    for name, options in _stations(path, columns, sheet):
        table = wx.read_river(
            path, columns=columns, sheet=sheet, **options
        )
        out.append(River(name, table, notes=table.attrs["log"]))
    if not {"concentration", "turbidity"} & set(out[0].data):
        raise WatexError(
            "A river station needs a concentration or a turbidity."
        )
    return out


def read_analyses(path: Path, columns: Any, sheet: Any) -> list[River]:
    """Read contaminants alone, without the flow of the river."""
    empty = pd.DataFrame({"date": pd.to_datetime([])})
    out = []
    for name, options in _stations(path, columns, sheet):
        table = wx.read_contaminants(
            path, columns=columns, sheet=sheet, **options
        )
        out.append(
            River(
                name,
                empty,
                contaminants=_plain(table),
                notes=table.attrs["log"],
            )
        )
    return out


def find_analyses(path: Path, columns: Any, sheet: Any) -> list[River]:
    """Read contaminants, if nobody said that the file has some."""
    out = read_analyses(path, columns, sheet)
    if not set(out[0].contaminants) & set(LIMITS):
        raise WatexError("There is no metal, PAH or PCB.")
    return out


def _stations(path: Path, columns: Any, sheet: Any):
    """Yield the name and the options of each station of a file."""
    table, _ = read_table(path, sheet=sheet)
    found, _ = find_columns(
        table, [], ["date", "site"], columns=columns
    )
    place = found.get("site") or find_site(table, found)
    names = [] if place is None else table[place].dropna().unique()
    if len(names) < 2:
        yield path.stem, {}
        return
    for name in names:
        yield str(name), {"site": str(name)}


def join_samples(river: River, path: Path) -> None:
    """Give a station the bottles of its turbidity curve."""
    # A wrong file stops here, so it changes nothing.
    wx.TurbidityCurve().fit(path)
    table, _ = read_table(path)
    found, _ = find_columns(
        table, ["turbidity", "concentration"], ["date"]
    )
    table = table.rename(columns={v: k for k, v in found.items()})
    table = table[list(found)]
    river.samples = _plain(table)


def join_contaminants(river: River, path: Path) -> None:
    """Give a station the analyses of the laboratory."""
    found = list(_stations(path, None, None))
    names = [name for name, options in found if options]
    if names and river.name not in names:
        raise WatexError(
            f"{path.name} has several stations: {', '.join(names)}. "
            "Give this one the same name (F2), and read the file "
            "again."
        )
    options = {"site": river.name} if names else {}
    river.contaminants = _plain(wx.read_contaminants(path, **options))


def _plain(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table.attrs = {}
    return table


# What JSON can hold. The dates are texts there.


def _write(table: pd.DataFrame | None) -> dict[str, Any] | None:
    if table is None:
        return None
    out = {}
    for name in table:
        column = table[name]
        if pd.api.types.is_datetime64_any_dtype(column):
            texts = column.dt.strftime("%Y-%m-%dT%H:%M:%S.%f")
            values = [None if pd.isna(t) else t for t in texts]
            out[str(name)] = {"dates": values}
        else:
            out[str(name)] = [
                None if pd.isna(v) else v for v in column.tolist()
            ]
    return out


def _read(saved: dict[str, Any] | None) -> pd.DataFrame | None:
    if saved is None:
        return None
    out = {}
    for name, values in saved.items():
        if isinstance(values, dict):
            out[name] = pd.to_datetime(
                pd.Series(values["dates"], dtype=object)
            )
        elif any(isinstance(v, str) for v in values):
            out[name] = values
        elif name == "use":
            out[name] = np.array(values, dtype=bool)
        else:
            out[name] = np.array(values, dtype=float)
    return pd.DataFrame(out)


# Examples


def example_station() -> list[River]:
    """Return a river with three gaps, and its contaminants."""
    from watex.cli._examples import make_contaminants, make_river

    lab = _plain(wx.read_contaminants(make_contaminants()))
    return [River("Simulated river", make_river(), contaminants=lab)]


def example_sensor() -> list[River]:
    """Return a real sensor of turbidity, one value each hour."""
    return [
        River(
            "Mara River",
            wx.datasets.load_mara(),
            samples=_plain(wx.datasets.load_mara_samples()),
            fill=False,
        )
    ]


def example_basin() -> list[River | Basin]:
    """Return three tributaries, their outlet, and the budget."""
    from watex.cli._examples import make_basin

    files = make_basin()
    lead = files.pop("lead.csv")
    rivers = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for file, table in files.items():
            name = Path(file).stem
            lab = wx.read_contaminants(lead, site=name)
            rivers.append(
                River(
                    name.capitalize(),
                    table,
                    contaminants=_plain(lab),
                    fill=False,
                    year_start=9,
                )
            )
    *inputs, outlet = [river.name for river in rivers]
    basin = Basin("Budget of the basin", outlet, inputs, year_start=9)
    return [basin, *rivers]
