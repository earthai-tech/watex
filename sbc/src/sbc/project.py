"""What a project holds, and how it is saved. No window here."""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

import watex as wx
from watex.exceptions import ValidationError, WatexError
from watex.processing import SpreadSpectrumProcessor
from watex.survey import (
    ElectricalSurvey,
    SpectralSurvey,
    SpreadSpectrumSurvey,
)

from .rivers import Basin, River
from .storage import StorageError, pack, unpack

SUFFIX = ".sbc"
_FORMAT = 2


class ProjectError(Exception):
    """A project file that can not be read."""


@dataclass
class LayerModel:
    """Layers under a sounding, found or drawn by hand.

    ``shifts`` has the factor of the curve measured with each MN/2,
    and ``table`` the 95 percent intervals. Both come from the
    inversion.
    """

    resistivity: np.ndarray
    thickness: np.ndarray
    shifts: dict[float, float] = field(default_factory=dict)
    table: pd.DataFrame | None = None
    covariance: np.ndarray | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def n_layers(self) -> int:
        return len(self.resistivity)

    @property
    def depth(self) -> np.ndarray:
        """Bottom of each layer except the last (m)."""
        return np.cumsum(self.thickness)

    def edited(
        self, resistivity: np.ndarray, thickness: np.ndarray
    ) -> LayerModel:
        """Return other layers. The intervals are no longer true."""
        return LayerModel(
            np.asarray(resistivity, dtype=float),
            np.asarray(thickness, dtype=float),
            dict(self.shifts),
        )

    def split(self, layer: int) -> LayerModel:
        """Cut one layer in two equal parts."""
        rho = np.insert(
            self.resistivity, layer, self.resistivity[layer]
        )
        if layer < len(self.thickness):
            half = self.thickness[layer] / 2
            thick = np.insert(self.thickness, layer, half)
            thick[layer + 1] = half
        else:
            # The last layer has no bottom: give one to its top part.
            last = self.thickness[-1] if len(self.thickness) else 5.0
            thick = np.append(self.thickness, last)
        return self.edited(rho, thick)

    def without(self, layer: int) -> LayerModel:
        """Give the place of one layer to the one above it."""
        if self.n_layers == 1:
            raise ValueError("A model needs at least one layer.")
        rho = np.delete(self.resistivity, layer)
        thick = self.thickness.copy()
        if layer == len(thick):
            thick = thick[:-1]
        elif layer == 0:
            thick[1:2] += thick[0]
            thick = thick[1:]
        else:
            thick[layer - 1] += thick[layer]
            thick = np.delete(thick, layer)
        return self.edited(rho, thick)

    def to_dict(self) -> dict[str, Any]:
        return {
            "resistivity": self.resistivity.tolist(),
            "thickness": self.thickness.tolist(),
            "shifts": [[k, v] for k, v in self.shifts.items()],
            "table": _pack(self.table),
            "covariance": (
                None
                if self.covariance is None
                else self.covariance.tolist()
            ),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> LayerModel:
        table = _unpack(saved["table"])
        if table is not None:
            table.index = pd.RangeIndex(
                1, len(table) + 1, name="layer"
            )
        cov = saved["covariance"]
        return cls(
            np.array(saved["resistivity"], dtype=float),
            np.array(saved["thickness"], dtype=float),
            {float(k): float(v) for k, v in saved["shifts"]},
            table,
            None if cov is None else np.array(cov, dtype=float),
            list(saved["notes"]),
        )


@dataclass
class Sounding:
    """One vertical electrical sounding.

    ``data`` has ``ab2``, ``mn2`` (it can be empty), ``resistivity``
    and ``use``, which is False for a masked measurement.
    """

    kind: ClassVar[str] = "sounding"

    name: str
    data: pd.DataFrame
    position: float | None = None
    elevation: float | None = None
    array: str = "schlumberger"
    n_layers: int = 3
    error: float = 0.05
    model: LayerModel | None = None
    undo: list[LayerModel | None] = field(
        default_factory=list, repr=False
    )

    def __post_init__(self) -> None:
        self.data = _with_use(self.data, ("ab2", "mn2", "resistivity"))

    def set_model(self, model: LayerModel | None) -> None:
        """Change the layers. ``step_back`` returns to the others."""
        self.undo.append(self.model)
        del self.undo[:-50]
        self.model = model
        if model is not None:
            self.n_layers = model.n_layers

    def step_back(self) -> None:
        if self.undo:
            self.model = self.undo.pop()
            if self.model is not None:
                self.n_layers = self.model.n_layers

    def used(self) -> pd.DataFrame:
        """Return the measurements that are complete and not masked."""
        rows = self.data[self.data["use"].astype(bool)]
        rows = rows.dropna(subset=["ab2", "resistivity"])
        rows = rows[["ab2", "mn2", "resistivity"]]
        if rows["mn2"].isna().any():
            rows = rows.drop(columns="mn2")
        return rows.reset_index(drop=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "data": _pack(self.data),
            "position": self.position,
            "elevation": self.elevation,
            "array": self.array,
            "n_layers": self.n_layers,
            "error": self.error,
            "model": self.model and self.model.to_dict(),
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Sounding:
        model = saved["model"]
        return cls(
            **{
                **saved,
                "data": _unpack(saved["data"]),
                "model": model and LayerModel.from_dict(model),
            }
        )


@dataclass
class Profile:
    """One resistivity profile, to choose where to drill."""

    kind: ClassVar[str] = "profile"

    name: str
    data: pd.DataFrame
    station: float | None = None
    constraints: str = ""
    buffer: float | None = None
    method: str = "shoulders"
    result: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self.data = _with_use(self.data, ("station", "resistivity"))

    def used(self) -> pd.DataFrame:
        rows = self.data[self.data["use"].astype(bool)]
        rows = rows.dropna(subset=["station", "resistivity"])
        return rows.drop(columns="use").reset_index(drop=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "data": _pack(self.data),
            "station": self.station,
            "constraints": self.constraints,
            "buffer": self.buffer,
            "method": self.method,
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Profile:
        return cls(**{**saved, "data": _unpack(saved["data"])})


@dataclass
class Line:
    """One line of many electrodes, for ERT, IP, SIP and SSIP.

    ``data`` is what the file holds: one survey, the same one at
    several frequencies, or the recordings of a spread-spectrum
    current. ``survey`` is what the tables and the pseudosections
    show: one row for each measurement, on the ground that the person
    chose.

    ``ground`` has ``x`` and ``elevation`` (m). Without it, the one
    of the file is used. ``b`` is the far electrode of the
    recordings.
    """

    kind: ClassVar[str] = "line"

    name: str
    data: ElectricalSurvey | SpectralSurvey | SpreadSpectrumSurvey
    use: np.ndarray | None = None
    method: str | None = None
    style: str = "smooth"
    robust: bool = True
    error: float = 0.03
    phase_error: float = 1.0
    flatness: float = 1.0
    depth: float | None = None
    max_iter: int = 10
    n_bands: int = 4
    remove_coupling: bool = True
    b: float | None = None
    ground: pd.DataFrame | None = None
    along_ground: bool = False
    stations: bool = False
    views: list[str] | None = None
    frequency: float | None = None
    result: Any = field(default=None, repr=False)
    survey: ElectricalSurvey = field(init=False, repr=False)
    notes: list[str] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.prepare()
        if self.method is None:
            self.method = self.methods[-1]

    @property
    def methods(self) -> list[str]:
        """The inversions that the data allow, the richest last."""
        out = ["ERT"]
        if {"phase", "chargeability"} & set(self.survey.data):
            out.append("IP")
        if isinstance(self.data, SpectralSurvey):
            out.append("SIP")
        if isinstance(self.data, SpreadSpectrumSurvey):
            out.append("SSIP")
        return out

    @property
    def own_ground(self) -> pd.DataFrame:
        """The ground of the file. It is flat if the file has none."""
        data = self.data
        if isinstance(data, SpectralSurvey):
            data = data.surveys[0]
        if data.topography is not None:
            return data.topography
        x = self.places
        return pd.DataFrame({"x": [x[0], x[-1]], "elevation": 0.0})

    @property
    def places(self) -> np.ndarray:
        """Distances of the electrodes, as the file has them (m)."""
        if not isinstance(self.data, SpreadSpectrumSurvey):
            return self.data.electrodes["x"].to_numpy()
        shots = self.data.shots
        every = np.concatenate(
            [[s.a for s in shots]]
            + [np.append(s.m, s.n) for s in shots]
        )
        return np.unique(every[np.isfinite(every)])

    @property
    def has_hills(self) -> bool:
        return bool(np.ptp(self.survey.topography["elevation"]) > 0)

    def prepare(self) -> None:
        """Put the data on the ground, and find what to show.

        Call it after a change of ``data``, ``b`` or ``ground``. If
        it fails, the line is as before.
        """
        placed = self._placed()
        if isinstance(placed, SpreadSpectrumSurvey):
            work = SpreadSpectrumProcessor().fit(placed)
            # For a survey, a far electrode has no position.
            table = work.table_.replace([np.inf, -np.inf], np.nan)
            survey = ElectricalSurvey(table, placed.topography)
            notes = work.fit_log_
        elif isinstance(placed, SpectralSurvey):
            survey = placed.surveys[0].with_data(
                phase=np.median(placed.phase, axis=1)
            )
            notes = placed.log
        else:
            survey, notes = placed, placed.log
        self._ready, self.survey = placed, survey
        self.notes = [*notes]
        self.result = None
        if self.use is None or len(self.use) != len(survey):
            self.use = np.ones(len(survey), dtype=bool)

    def _placed(self):
        data = self.data
        if self.b is not None:
            if not isinstance(data, SpreadSpectrumSurvey):
                raise ValidationError(
                    "Only recordings can have another electrode B."
                )
            moved = SpreadSpectrumSurvey(
                [
                    replace(shot, b=float(self.b))
                    for shot in data.shots
                ],
                data.topography,
            )
            moved.log.append(
                f"The second current electrode is at {self.b:g} m."
            )
            data = moved
        if self.ground is None:
            return data
        return data.with_topography(
            self.ground, along_ground=self.along_ground
        )

    def change(self, **values: Any) -> None:
        """Change ``b`` or the ground, or nothing if it is wrong."""
        before = {name: getattr(self, name) for name in values}
        for name, value in values.items():
            setattr(self, name, value)
        try:
            self.prepare()
        except Exception:
            for name, value in before.items():
                setattr(self, name, value)
            raise

    def used(self):
        """Return what the chosen method needs, without the masked."""
        if not self.use.any():
            raise ValidationError(
                f"{self.name} has no measurement in use."
            )
        if self.method == "SIP":
            return self._ready.select(self.use)
        if self.method == "SSIP":
            return self._recordings()
        return self.survey.select(self.use)

    def _recordings(self) -> SpreadSpectrumSurvey:
        """Return the recordings without the masked channels."""
        every = self._ready
        if self.use.all():
            return every
        table = self.survey.to_frame()[~self.use]
        masked = {
            tuple(row)
            for row in table[["a", "m", "n"]].round(3).to_numpy()
        }
        shots = []
        for shot in every.shots:
            a = round(shot.a, 3)
            places = np.round(np.column_stack([shot.m, shot.n]), 3)
            keep = np.array(
                [(a, m, n) not in masked for m, n in places]
            )
            if keep.any():
                shots.append(
                    replace(
                        shot,
                        m=shot.m[keep],
                        n=shot.n[keep],
                        voltage=shot.voltage[keep],
                    )
                )
        out = SpreadSpectrumSurvey(shots, every.topography)
        out.log = list(every.log)
        return out

    def to_dict(self) -> dict[str, Any]:
        try:
            result = pack(self.result)
        except StorageError:
            result = None
        return {
            **{name: getattr(self, name) for name in _LINE},
            "data": pack(self.data),
            "ground": pack(self.ground),
            "use": self.use.tolist(),
            "result": result,
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Line:
        saved = dict(saved)
        if "table" in saved:
            return cls._from_first_format(saved)
        result = saved.pop("result")
        line = cls(
            data=unpack(saved.pop("data")),
            ground=unpack(saved.pop("ground")),
            use=np.array(saved.pop("use"), dtype=bool),
            **saved,
        )
        # A result of another watex can be different: the data stay.
        with contextlib.suppress(Exception):
            line.result = unpack(result)
        if line.result is not None:
            line.restore()
        return line

    def restore(self) -> None:
        """Give back what a saved result does not hold."""
        if isinstance(self.result, wx.SSIP):
            with contextlib.suppress(WatexError):
                self.result.processor_ = SpreadSpectrumProcessor(
                    n_bands=self.result.n_bands,
                    remove_coupling=self.result.remove_coupling,
                ).fit(self._recordings())

    @classmethod
    def _from_first_format(cls, saved: dict[str, Any]) -> Line:
        survey = ElectricalSurvey(
            _unpack(saved.pop("table")),
            _unpack(saved.pop("topography")),
        )
        survey.frequency = saved.pop("frequency")
        use = np.array(saved.pop("use"), dtype=bool)
        return cls(data=survey, use=use, **saved)


# Settings of a line that JSON can write as they are.
_LINE = (
    *("name", "method", "style", "robust", "error", "phase_error"),
    *("flatness", "depth", "max_iter", "n_bands", "remove_coupling"),
    *("b", "along_ground", "stations", "views", "frequency"),
)


@dataclass
class CrossSection:
    """Several soundings seen together. ``members`` has their names."""

    kind: ClassVar[str] = "section"

    name: str
    members: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "members": self.members}

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> CrossSection:
        return cls(**saved)


@dataclass
class FieldMap:
    """Measurements of many places: parallel lines, or boreholes."""

    kind: ClassVar[str] = "map"

    name: str
    data: pd.DataFrame
    quantity: str = "resistivity"
    west: bool = False
    notes: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.data = _with_use(self.data, ())
        if self.quantity not in self.quantities:
            self.quantity = self.quantities[0]

    @property
    def quantities(self) -> list[str]:
        """Return the columns that a map can show."""
        places = {
            *("use", "line", "station", "easting", "northing"),
            *("longitude", "latitude"),
        }
        return [
            c
            for c in self.data.select_dtypes("number")
            if c not in places and self.data[c].notna().any()
        ]

    @property
    def has_lines(self) -> bool:
        return "line" in self.data

    @property
    def has_degrees(self) -> bool:
        return "longitude" in self.data

    def used(self) -> pd.DataFrame:
        rows = self.data[self.data["use"].astype(bool)]
        places = {"easting", "northing", "longitude", "latitude"}
        rows = rows.dropna(
            subset=[self.quantity, *(places & set(rows))]
        )
        if self.west and self.has_degrees:
            rows = rows.assign(longitude=-rows["longitude"].abs())
        return rows.drop(columns="use").reset_index(drop=True)

    def profiles(self) -> list[Profile]:
        """Return each line, to choose where to drill."""
        names = [
            c
            for c in ("station", "resistivity", "easting", "northing")
            if c in self.data
        ]
        kept = self.data[self.data["use"].astype(bool)]
        return [
            Profile(
                f"{self.name} line {_write_line(line)}",
                rows[names].sort_values("station"),
            )
            for line, rows in kept.groupby("line")
            if len(rows) > 2
        ]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "data": _pack(self.data),
            "quantity": self.quantity,
            "west": self.west,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> FieldMap:
        return cls(**{**saved, "data": _unpack(saved["data"])})


@dataclass
class Fence:
    """Lines in 3D. ``data`` has points of the path of each line."""

    kind: ClassVar[str] = "fence"

    name: str
    data: pd.DataFrame
    shown: str = "fence"
    quantity: str = "resistivity"
    hidden: list[str] = field(default_factory=list)
    depths: str = ""
    height: float | None = None
    turn: list[float] | None = None
    boreholes: pd.DataFrame | None = None
    # The places are only a guess until someone gives them.
    guessed: bool = False
    cut: bool = True
    block_turn: list[float] | None = None
    style: str = "blocky"
    robust: bool = True
    error: float = 0.03
    flatness: float = 1.0
    depth: float | None = None
    max_iter: int = 10
    #: One inversion of all the lines, and the places that it used.
    result: Any = field(default=None, repr=False)
    inverted: str = ""

    def __post_init__(self) -> None:
        self.data = _with_use(self.data, ("easting", "northing"))
        self.data["line"] = self.data["line"].astype(str)

    @property
    def names(self) -> list[str]:
        """The names of the lines, in the order of the table."""
        return list(dict.fromkeys(self.data["line"]))

    def used(self) -> pd.DataFrame:
        rows = self.data[self.data["use"].astype(bool)]
        rows = rows.dropna(subset=["easting", "northing"])
        return rows.drop(columns="use").reset_index(drop=True)

    def heights(self) -> pd.DataFrame | None:
        """Return the ground, if the places have an elevation."""
        rows = self.used()
        if "elevation" not in rows or rows["elevation"].isna().any():
            return None
        return rows

    def places(self) -> str:
        """Return a text that changes when a place does."""
        return self.used().round(3).to_csv(index=False)

    def read_depths(self) -> list[float] | None:
        """Return the depths of the maps, or None for the usual."""
        texts = self.depths.replace(";", " ").split()
        return [float(t.replace(",", ".")) for t in texts] or None

    def place(self, line: Line) -> None:
        """Put a line beside the others, until its place is known."""
        x = line.places
        count = len(self.names)
        rows = pd.DataFrame(
            {
                "use": True,
                "line": line.name,
                "easting": [0.0, float(x[-1] - x[0])],
                "northing": 0.3 * count * float(x[-1] - x[0]),
            }
        )
        self.data = pd.concat([self.data, rows], ignore_index=True)
        self.guessed = True

    def to_dict(self) -> dict[str, Any]:
        return {
            **{name: getattr(self, name) for name in _FENCE},
            "data": _pack(self.data),
            "boreholes": _pack(self.boreholes),
            "result": self._pack_result(),
        }

    def _pack_result(self) -> Any:
        try:
            return pack(self.result)
        except StorageError:
            return None

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Fence:
        tables = {
            n: _unpack_text(saved[n]) for n in ("data", "boreholes")
        }
        saved = dict(saved)
        result = saved.pop("result", None)
        out = cls(**{**saved, **tables})
        # A result of another watex can be different: the data stay.
        with contextlib.suppress(Exception):
            out.result = unpack(result)
        return out


_FENCE = (
    *("name", "shown", "quantity", "hidden", "depths", "height"),
    *("turn", "guessed", "cut", "block_turn", "style", "robust"),
    *("error", "flatness", "depth", "max_iter", "inverted"),
)


def _write_line(line: Any) -> str:
    return f"{line:g}" if isinstance(line, float) else str(line)


Item = (
    Sounding
    | Profile
    | Line
    | CrossSection
    | FieldMap
    | Fence
    | River
    | Basin
)
_KINDS = {
    c.kind: c
    for c in (
        *(Sounding, Profile, Line),
        *(CrossSection, FieldMap, Fence),
        *(River, Basin),
    )
}


class Project:
    """The items of a project, each with its own name."""

    def __init__(self) -> None:
        self.items: list[Item] = []
        self.path: Path | None = None
        #: Number of changes, to know when a copy is out of date.
        self.edits = 0
        self._changed = False

    @property
    def changed(self) -> bool:
        """Whether something is not in the file yet."""
        return self._changed

    @changed.setter
    def changed(self, value: bool) -> None:
        self._changed = value
        self.edits += value

    def __iter__(self) -> Iterator[Item]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)

    def of_kind(self, kind: str) -> list[Item]:
        return [item for item in self.items if item.kind == kind]

    def add(self, item: Item) -> Item:
        item.name = self.free_name(item.name)
        self.items.append(item)
        self.changed = True
        return item

    def remove(self, item: Item) -> None:
        self.items = [
            other for other in self.items if other is not item
        ]
        for section in self.of_kind("section"):
            if (
                item.kind == "sounding"
                and item.name in section.members
            ):
                section.members.remove(item.name)
        if isinstance(item, Line):
            for fence in self.of_kind("fence"):
                gone = fence.data["line"] == item.name
                fence.data = fence.data[~gone].reset_index(drop=True)
        if isinstance(item, River):
            for other in self.near(item):
                if item.name in other.members:
                    other.members.remove(item.name)
                if getattr(other, "outlet", None) == item.name:
                    other.outlet = ""
                other.result = None
        self.changed = True

    def rename(self, item: Item, name: str) -> None:
        name = name.strip()
        if not name or name == item.name:
            return
        near = self.near(item) if isinstance(item, River) else []
        old, item.name = item.name, ""
        item.name = self.free_name(name)
        for section in self.of_kind("section"):
            if item.kind == "sounding":
                section.members = [
                    item.name if m == old else m
                    for m in section.members
                ]
        if isinstance(item, Line):
            for fence in self.of_kind("fence"):
                fence.data["line"] = fence.data["line"].replace(
                    old, item.name
                )
                fence.hidden = [
                    item.name if n == old else n for n in fence.hidden
                ]
        for other in near:
            other.members = [
                item.name if m == old else m for m in other.members
            ]
            if getattr(other, "outlet", None) == old:
                other.outlet = item.name
            # The old name is in its figures and tables.
            other.result = None
        self.changed = True

    def free_name(self, name: str) -> str:
        """Return the name, with a number if it is already taken."""
        taken = {item.name for item in self.items}
        found, count = name, 2
        while found in taken:
            found, count = f"{name} ({count})", count + 1
        return found

    def members(self, section: CrossSection) -> list[Sounding]:
        """Return the soundings of a section, along the line."""
        known = {s.name: s for s in self.of_kind("sounding")}
        found = [known[n] for n in section.members if n in known]
        if all(s.position is not None for s in found):
            found.sort(key=lambda s: s.position)
        return found

    def near(self, river: River) -> list[River | Basin]:
        """Return the budgets and the rivers that use a station."""
        return [
            item
            for item in (
                *self.of_kind("basin"),
                *self.of_kind("river"),
            )
            if river.name in item.members
            or getattr(item, "outlet", None) == river.name
        ]

    def rivers(self) -> dict[str, River]:
        """Return the stations of the project, with their names."""
        return {r.name: r for r in self.of_kind("river")}

    def forget(self, item: River | Basin) -> None:
        """Remove the results that a change made wrong."""
        item.result = None
        for other in self.near(item) if item.kind == "river" else ():
            other.result = None

    def lines_of(self, fence: Fence) -> list[Line]:
        """Return the lines of a view in 3D."""
        known = {s.name: s for s in self.of_kind("line")}
        return [known[n] for n in fence.names if n in known]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        self.write(path)
        self.path, self.changed = path, False

    def write(self, path: Path) -> None:
        """Write a file. The project stays the one of its own file."""
        content = {
            "format": _FORMAT,
            "items": [
                {"kind": item.kind, **item.to_dict()}
                for item in self.items
            ],
        }
        text = json.dumps(content, allow_nan=False)
        # A failure while writing must not destroy the old project.
        draft = path.with_name(path.name + ".tmp")
        with open(draft, "w", encoding="utf-8") as file:
            file.write(text)
            # The text must be on the disk before the old file goes.
            file.flush()
            os.fsync(file.fileno())
        draft.replace(path)

    @classmethod
    def load(cls, path: str | Path) -> Project:
        path = Path(path)
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            version = saved["format"]
            if not isinstance(version, int):
                raise TypeError
        except (ValueError, KeyError, TypeError) as error:
            raise ProjectError(
                f"{path.name} is not an SBC project."
            ) from error
        if version > _FORMAT:
            raise ProjectError(
                f"{path.name} was saved by a newer SBC. Update SBC to "
                "open it."
            )
        project = cls()
        try:
            for one in saved["items"]:
                kind = _KINDS[one.pop("kind")]
                project.items.append(kind.from_dict(one))
        except Exception as error:
            # The file can be wrong in any way.
            raise ProjectError(
                f"{path.name} is damaged: {error}"
            ) from error
        project.path = path
        return project


def _with_use(
    data: pd.DataFrame, columns: tuple[str, ...]
) -> pd.DataFrame:
    data = data.copy()
    data.attrs = {}
    for name in columns:
        if name not in data:
            data[name] = np.nan
        data[name] = data[name].astype(float)
    if "use" not in data:
        data["use"] = True
    data["use"] = data["use"].astype(bool)
    others = [c for c in data if c not in (*columns, "use")]
    return data[[*columns, *others, "use"]].reset_index(drop=True)


def _pack(table: pd.DataFrame | None) -> dict[str, list] | None:
    if table is None:
        return None
    return {
        str(name): [
            None if pd.isna(v) else v for v in table[name].tolist()
        ]
        for name in table
    }


def _unpack_text(saved: dict[str, list] | None) -> Any:
    """Return a table where some columns hold texts."""
    return None if saved is None else pd.DataFrame(saved)


def _unpack(saved: dict[str, list] | None) -> pd.DataFrame | None:
    if saved is None:
        return None
    table = pd.DataFrame(saved)
    # A column with only None would hold objects.
    return table.astype(
        {c: float for c in table if table[c].dtype == object}
    )
