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
from watex.processing import DataProcessor, SpreadSpectrumProcessor
from watex.processing._processor import from_survey
from watex.processing._work import Work, drop_channels
from watex.survey import (
    ElectricalSurvey,
    SpectralSurvey,
    SpreadSpectrumSurvey,
)

from .storage import StorageError, pack, unpack

#: Ready settings of the blocks: their values, and their names.
SPEEDS: dict[str, dict[str, Any]] = {
    "fast": {"block_width": 1.0, "cells": 2},
    "usual": {},
    "fine": {"block_width": 0.25},
}

SUFFIX = ".sbc"
_FORMAT = 4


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
class Processed:
    """Base of what can be corrected before the inversion.

    ``steps`` has what was done to the data, by hand too, and ``raw``
    the data before the first step. Without a step, ``raw`` is None.
    """

    raw: Any = field(default=None, kw_only=True, repr=False)
    steps: list[Any] = field(
        default_factory=list, kw_only=True, repr=False
    )
    _work: DataProcessor | None = field(
        default=None, init=False, repr=False
    )

    def _start_work(self) -> Work:
        """Return the data before the steps."""
        raise NotImplementedError

    def _take(self, work: Work) -> None:
        """Use the data that the steps gave."""
        raise NotImplementedError

    @property
    def can_process(self) -> bool:
        """Whether the table is complete enough for the steps."""
        return True

    @property
    def work(self) -> DataProcessor:
        """The steps, to look at. Change them with ``process``."""
        if self._work is None:
            work = DataProcessor(self.steps)
            self._work = work.fit(self._start_work())
        return self._work

    def process(self, name: str, **options: Any) -> str:
        """Do one step, and return what it did."""
        self.work.apply(name, **options)
        self._store()
        return self.work.fit_log_[-1]

    def undo_step(self) -> None:
        self.work.undo()
        self._store()

    def redo_step(self) -> None:
        self.work.redo()
        self._store()

    def reset_steps(self) -> None:
        """Return to the data of the file."""
        self.work.reset()
        self._store()

    def _store(self) -> None:
        if self.raw is None:
            self.raw = self._keep_raw()
        self.steps = self.work.recipe(by_hand=True)
        self._take(self.work.work_)

    def _keep_raw(self) -> Any:
        return self.data

    def forget_steps(self) -> None:
        """Make the data of now the first ones."""
        self.raw, self.steps, self._work = None, [], None

    def _pack_steps(self) -> dict[str, Any]:
        steps = [[name, pack(_plain(o))] for name, o in self.steps]
        raw = self.raw if self.steps else None
        return {"steps": steps, "raw": self._pack_raw(raw)}

    def _pack_raw(self, raw: Any) -> Any:
        return _pack(raw)


def _plain(options: dict[str, Any]) -> dict[str, Any]:
    """Return options that a project file can hold."""
    out = {}
    for name, value in options.items():
        if isinstance(value, (np.ndarray, list, tuple)):
            value = [int(row) for row in value]
        out[name] = value
    return out


def _unpack_steps(saved: list[Any] | None) -> list[Any]:
    return [(name, unpack(options)) for name, options in saved or ()]


@dataclass
class _Points(Processed):
    """A table of points: a sounding or a profile."""

    _needed: ClassVar[tuple[str, ...]] = ()

    def used(self) -> pd.DataFrame:
        """Return the measurements that are complete and in use."""
        rows = self.data[self.data["use"].astype(bool)]
        rows = rows.dropna(subset=list(self._needed))
        return rows.drop(columns="use").reset_index(drop=True)

    @property
    def can_process(self) -> bool:
        rows = self.data[list(self._needed)]
        return len(rows) > 0 and not rows.isna().any(axis=None)

    def _start_work(self) -> Work:
        table = self.data if self.raw is None else self.raw
        return Work(self.kind, table.reset_index(drop=True).copy())

    def _take(self, work: Work) -> None:
        self.data = work.table.copy()
        self.__post_init__()

    def _pack_look(self, *names: str) -> dict[str, Any]:
        """Return what is not usual.

        An older SBC then still opens the project.
        """
        return {
            name: getattr(self, name)
            for name in names
            if getattr(self, name) != getattr(type(self), name)
        }


@dataclass
class Sounding(_Points):
    """One vertical electrical sounding.

    ``data`` has ``ab2``, ``mn2`` (it can be empty), ``resistivity``
    and ``use``, which is False for a masked measurement.
    """

    kind: ClassVar[str] = "sounding"
    _needed: ClassVar[tuple[str, ...]] = ("ab2", "resistivity")

    name: str
    data: pd.DataFrame
    position: float | None = None
    elevation: float | None = None
    array: str = "schlumberger"
    n_layers: int = 3
    error: float = 0.05
    model: LayerModel | None = None
    #: Draw the column of the ground beside the layers.
    show_ground: bool = False
    #: What to return to: layers, or "data" for a step of the data.
    undo: list[LayerModel | str | None] = field(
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
        """Take back the last change, of the layers or the data."""
        if not self.undo:
            return
        if self.undo[-1] == "data":
            self.undo_step()
            return
        self.model = self.undo.pop()
        if self.model is not None:
            self.n_layers = self.model.n_layers

    def _store(self) -> None:
        super()._store()
        marks = [i for i, x in enumerate(self.undo) if x == "data"]
        extra = len(marks) - len(self.steps)
        for place in reversed(marks[len(self.steps) :]):
            del self.undo[place]
        self.undo += ["data"] * max(0, -extra)

    def forget_steps(self) -> None:
        super().forget_steps()
        self.undo = [x for x in self.undo if x != "data"]

    def used(self) -> pd.DataFrame:
        """Return the measurements that are complete and in use."""
        rows = super().used()[["ab2", "mn2", "resistivity"]]
        if rows["mn2"].isna().any():
            rows = rows.drop(columns="mn2")
        return rows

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
            **self._pack_look("show_ground"),
            **self._pack_steps(),
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Sounding:
        model = saved["model"]
        return cls(
            **{
                **saved,
                "data": _unpack(saved["data"]),
                "model": model and LayerModel.from_dict(model),
                "raw": _unpack(saved.get("raw")),
                "steps": _unpack_steps(saved.get("steps")),
            }
        )


@dataclass
class Profile(_Points):
    """One resistivity profile, to choose where to drill."""

    kind: ClassVar[str] = "profile"
    _needed: ClassVar[tuple[str, ...]] = ("station", "resistivity")

    name: str
    data: pd.DataFrame
    station: float | None = None
    constraints: str = ""
    buffer: float | None = None
    method: str = "shoulders"
    #: 0 joins the stations with straight lines, 1 with a curve, and
    #: an odd number averages that many stations first.
    smooth: int = 0
    line_color: str = ""
    line_style: str = "solid"
    #: Draw all the anomalies and the zones, not only the best one.
    show_all: bool = False
    min_drop: float = 0.2
    result: Any = field(default=None, repr=False)
    #: The last interpretation, with the result and the drop it is of.
    _read: tuple[Any, float, Any] = field(
        default=(None, 0.0, None),
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        self.data = _with_use(self.data, ("station", "resistivity"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "data": _pack(self.data),
            "station": self.station,
            "constraints": self.constraints,
            "buffer": self.buffer,
            "method": self.method,
            **self._pack_look(
                *("smooth", "line_color", "line_style"),
                *("show_all", "min_drop"),
            ),
            **self._pack_steps(),
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Profile:
        return cls(
            **{
                **saved,
                "data": _unpack(saved["data"]),
                "raw": _unpack(saved.get("raw")),
                "steps": _unpack_steps(saved.get("steps")),
            }
        )


@dataclass
class Line(Processed):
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
    settings: wx.SectionSettings = field(
        default_factory=wx.SectionSettings
    )
    fill: str = "contours"
    dots: bool = False
    whole: bool = False
    veil: bool = False
    top_only: bool = False
    small_ticks: bool = False
    drilled: bool = True
    #: Limits of the kinds of ground: mV/V or mrad, and ohm.m.
    polarized_over: float | None = None
    conductive_under: float | None = None
    #: MADF: what to look for, and how to draw it.
    madf_target: str = "both"
    madf_share: float = 0.1
    madf_over: float | None = None
    madf_smooth: float = 0.7
    madf_points: bool = True
    madf_contours: bool = True
    madf_colors: str = ""
    #: The iteration to show. None is the last one.
    step: int | None = None
    result: Any = field(default=None, repr=False)
    survey: ElectricalSurvey = field(init=False, repr=False)
    _taken: Work | None = field(default=None, init=False, repr=False)
    _madf: tuple = field(
        default=(None, None, None), init=False, repr=False
    )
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
    def speed(self) -> str:
        """The ready settings that the blocks have, or "chosen"."""
        now = (self.settings.block_width, self.settings.cells)
        usual = wx.SectionSettings()
        for name, values in SPEEDS.items():
            ready = usual.change(**values)
            if now == (ready.block_width, ready.cells):
                return name
        return "chosen"

    @speed.setter
    def speed(self, name: str) -> None:
        if name in SPEEDS:
            usual = {"block_width": 0.5, "cells": 4}
            self.settings = self.settings.change(
                **(usual | SPEEDS[name])
            )

    def make_inversion(self, **changed: Any) -> wx.ERT:
        """Return the inversion of watex with the settings here."""
        names = ["style", "robust", "error", "flatness", "depth"]
        names += ["max_iter", "settings"]
        if self.method in ("SIP", "SSIP"):
            names.append("phase_error")
        if self.method == "SSIP":
            names += ["n_bands", "remove_coupling"]
        options = {name: getattr(self, name) for name in names}
        return getattr(wx, self.method)(**(options | changed))

    @property
    def shows_madf(self) -> bool:
        """If the figure has the MADF of a result."""
        return self.result is not None and "madf" in (self.views or ())

    def find_unusual(self) -> wx.MADF:
        """Return the MADF of the result, with the settings here."""
        options = {
            "target": self.madf_target,
            "share": self.madf_share,
            "threshold": self.madf_over or "youden",
        }
        # The window asks often.
        result, known, found = self._madf
        if result is not self.result or known != options:
            # Without a fixed seed, the zones would change each time.
            found = wx.MADF(**options, random_state=0)
            found.fit(self.result)
            self._madf = self.result, options, found
        return found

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

    def _with_b(self, data: Any) -> Any:
        """Return the data with the far electrode at its place."""
        if self.b is None:
            return data
        if not isinstance(data, SpreadSpectrumSurvey):
            raise ValidationError(
                "Only recordings can have another electrode B."
            )
        moved = SpreadSpectrumSurvey(
            [replace(shot, b=float(self.b)) for shot in data.shots],
            data.topography,
        )
        moved.log.append(
            f"The second current electrode is at {self.b:g} m."
        )
        return moved

    def _start_work(self) -> Work:
        data, use = self.raw or self._keep_raw()
        work = from_survey(self._with_b(data))
        work.table["use"] = use
        return work

    def _keep_raw(self) -> tuple[Any, np.ndarray]:
        return self.data, self.use

    def _take(self, work: Work) -> None:
        first = self.work.first_
        if self._taken is None or not work.same_values(self._taken):
            self.data = (
                self.raw[0]
                if work.same_values(first)
                else work.build(all_rows=True)
            )
            self.prepare()
        self.use, self.result = work.use, None
        self._taken = work

    def _pack_raw(self, raw: Any) -> Any:
        if raw is None:
            return None
        data, use = raw
        # The recordings are large: write them once if they can be.
        same = data is self.data
        return {
            "data": None if same else pack(data),
            "use": np.asarray(use).tolist(),
        }

    def _placed(self):
        data = self._with_b(self.data)
        if self.ground is None:
            return data
        return data.with_topography(
            self.ground, along_ground=self.along_ground
        )

    def change(self, **values: Any) -> None:
        """Change ``b`` or the ground, or nothing if it is wrong."""
        before = {
            name: getattr(self, name) for name in (*values, "data")
        }
        for name, value in values.items():
            setattr(self, name, value)
        try:
            if "b" in values:
                self._work = self._taken = None
            if "b" in values and self.steps:
                self._take(self.work.work_)
            else:
                self.prepare()
        except Exception:
            for name, value in before.items():
                setattr(self, name, value)
            self._work = self._taken = None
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
        lost = self.survey.to_frame()[~self.use]
        return drop_channels(self._ready, lost)

    def to_dict(self) -> dict[str, Any]:
        try:
            result = pack(self.result)
        except StorageError:
            result = None
        return {
            **{name: getattr(self, name) for name in _LINE},
            "settings": self.settings.to_dict(),
            "data": pack(self.data),
            "ground": pack(self.ground),
            "use": self.use.tolist(),
            "result": result,
            **self._pack_steps(),
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Line:
        saved = dict(saved)
        if "table" in saved:
            return cls._from_first_format(saved)
        result = saved.pop("result")
        data, raw = unpack(saved.pop("data")), saved.pop("raw", None)
        if raw is not None:
            first = raw["data"] and unpack(raw["data"])
            raw = first or data, np.array(raw["use"], dtype=bool)
        line = cls(
            data=data,
            raw=raw,
            steps=_unpack_steps(saved.pop("steps", None)),
            ground=unpack(saved.pop("ground")),
            use=np.array(saved.pop("use"), dtype=bool),
            settings=wx.SectionSettings.make(
                saved.pop("settings", None)
            ),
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
        found = self.result
        if not hasattr(found, "settings_"):
            # From before SBC 0.13.
            found.settings = None
            found.settings_ = wx.SectionSettings()
        blocks = found._cut(found.survey_, found.settings_)[1]
        if blocks.links.shape[1] == len(found.section_):
            found.blocks_ = blocks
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
    *("fill", "dots", "whole", "veil", "step"),
    *("top_only", "small_ticks", "drilled"),
    *("polarized_over", "conductive_under"),
    *("madf_target", "madf_share", "madf_over", "madf_smooth"),
    *("madf_points", "madf_contours", "madf_colors"),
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
    #: Between parallel sections: "true", "auto", or "chosen".
    apart: str = "true"
    spacing: float | None = None
    align: str = "map"
    bottom: float | None = None
    hills: bool = True
    distances: bool = True
    frame: str = "ruler"
    #: One under the other: names from the top, and their look.
    order: list[str] = field(default_factory=list)
    own_colors: bool = False
    #: Scale of colors under "each" section, or only "one".
    legend: str = "each"
    #: Sections in each row. 0 fits the window.
    columns: int = 0
    same_scale: bool = True
    fill: str = "contours"
    top_only: bool = True
    small_ticks: bool = True
    drilled: bool = True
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
    #: What a body to drill is. None is no limit.
    least_resistivity: float | None = None
    most_resistivity: float | None = None
    least_ip: float | None = None
    most_ip: float | None = None
    density: float | None = None
    dip: float = 60.0
    #: The bodies found, and the result and limits that they are of.
    bodies: Any = field(default=None, init=False, repr=False)
    bodies_of: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.data = _with_use(self.data, ("easting", "northing"))
        self.data["line"] = self.data["line"].astype(str)

    @property
    def names(self) -> list[str]:
        """The names of the lines, in the order of the table."""
        return list(dict.fromkeys(self.data["line"]))

    def ordered(self) -> list[str]:
        """Return the names from the top to the bottom."""
        first = [n for n in self.order if n in self.names]
        return [*first, *(n for n in self.names if n not in first)]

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

    def body_key(self) -> tuple[Any, ...]:
        """Return what the bodies depend on."""
        return (
            id(self.result),
            *(self.least_resistivity, self.most_resistivity),
            *(self.least_ip, self.most_ip, self.density),
        )

    def places(self) -> str:
        """Return a text that changes when a place does."""
        return self.used().round(3).to_csv(index=False)

    def read_depths(self) -> list[float] | None:
        """Return the depths of the maps, or None for the usual."""
        texts = self.depths.replace(";", " ").split()
        return [float(t.replace(",", ".")) for t in texts] or None

    def layout(self) -> dict[str, Any]:
        """Return how watex places and frames the sections."""
        spacing = {"auto": "auto", "chosen": self.spacing}
        return {
            "spacing": spacing.get(self.apart),
            "align": self.align,
            "depth": self.bottom,
            "flat": not self.hills,
            "frame": self.frame,
        }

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
    *("apart", "spacing", "align", "bottom", "hills", "distances"),
    *("frame", "order", "own_colors", "same_scale", "fill"),
    *("top_only", "small_ticks", "drilled"),
    *("columns", "legend", "least_resistivity", "most_resistivity"),
    *("least_ip", "most_ip", "density", "dip"),
)


def _write_line(line: Any) -> str:
    return f"{line:g}" if isinstance(line, float) else str(line)


Item = Sounding | Profile | Line | CrossSection | FieldMap | Fence
_KINDS = {
    c.kind: c
    for c in (
        *(Sounding, Profile, Line),
        *(CrossSection, FieldMap, Fence),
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
        self.changed = True

    def rename(self, item: Item, name: str) -> None:
        name = name.strip()
        if not name or name == item.name:
            return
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
                fence.order = [
                    item.name if n == old else n for n in fence.order
                ]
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
    if "date" in table:
        table = table.assign(date=table["date"].astype(str))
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
    if "date" in table:
        table["date"] = pd.to_datetime(table["date"], errors="coerce")
    # A column with only None would hold objects.
    return table.astype(
        {c: float for c in table if table[c].dtype == object}
    )
