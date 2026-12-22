"""What a project holds, and how it is saved. No window here."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from watex.survey import ElectricalSurvey

SUFFIX = ".sbc"
_FORMAT = 1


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
    """One line of many electrodes, for ERT and IP."""

    kind: ClassVar[str] = "line"

    name: str
    survey: ElectricalSurvey
    use: np.ndarray | None = None
    method: str = "ERT"
    style: str = "smooth"
    robust: bool = True
    error: float = 0.03
    flatness: float = 1.0
    depth: float | None = None
    max_iter: int = 10
    stations: bool = False
    views: list[str] | None = None
    result: Any = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if self.use is None:
            self.use = np.ones(len(self.survey), dtype=bool)

    @property
    def is_polarized(self) -> bool:
        """Whether the file has what IP needs."""
        return bool({"phase", "chargeability"} & set(self.survey.data))

    def used(self) -> ElectricalSurvey:
        return self.survey.select(self.use)

    def to_dict(self) -> dict[str, Any]:
        plain = (
            *("name", "method", "style", "robust", "error"),
            *("flatness", "depth", "max_iter", "stations", "views"),
        )
        return {
            **{name: getattr(self, name) for name in plain},
            "use": self.use.tolist(),
            "table": _pack(self.survey.to_frame()),
            "topography": _pack(self.survey.topography),
            "frequency": self.survey.frequency,
        }

    @classmethod
    def from_dict(cls, saved: dict[str, Any]) -> Line:
        saved = dict(saved)
        survey = ElectricalSurvey(
            _unpack(saved.pop("table")),
            _unpack(saved.pop("topography")),
        )
        survey.frequency = saved.pop("frequency")
        use = np.array(saved.pop("use"), dtype=bool)
        return cls(survey=survey, use=use, **saved)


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


Item = Sounding | Profile | Line | CrossSection
_KINDS = {c.kind: c for c in (Sounding, Profile, Line, CrossSection)}


class Project:
    """The items of a project, each with its own name."""

    def __init__(self) -> None:
        self.items: list[Item] = []
        self.path: Path | None = None
        self.changed = False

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

    def save(self, path: str | Path) -> None:
        path = Path(path)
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
        draft.write_text(text, encoding="utf-8")
        draft.replace(path)
        self.path, self.changed = path, False

    @classmethod
    def load(cls, path: str | Path) -> Project:
        path = Path(path)
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            version = saved["format"]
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
        except (KeyError, TypeError, ValueError) as error:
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


def _unpack(saved: dict[str, list] | None) -> pd.DataFrame | None:
    if saved is None:
        return None
    table = pd.DataFrame(saved)
    # A column with only None would hold objects.
    return table.astype(
        {c: float for c in table if table[c].dtype == object}
    )
