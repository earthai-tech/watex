"""Points of a line, whatever the data are, and their features."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.path import Path as Border
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, KDTree

from ...api.progress import current_tracker
from ...api.typing import NDArray
from ...exceptions import SurveyError, ValidationError
from ...io import read_ert
from ...io._ert import read_ground
from ...survey import ElectricalSurvey
from ...survey._ground import check_ground
from ..ert import ERT

# Fewer points than this do not say what is usual.
_FEWEST = 30
# Points that give the usual value of a depth.
_ENOUGH = 10
_TABLE = ("x", "depth", "resistivity")


@dataclass
class Line:
    """Resistivity at points of the ground, in rows of one depth."""

    x: NDArray
    depth: NDArray
    resistivity: NDArray
    row: NDArray
    electrodes: NDArray
    zone: tuple[NDArray, NDArray]
    ground: tuple[NDArray, NDArray] | None
    name: str
    #: "section" for the ground, "measured" for the measurements.
    source: str
    #: Rows of the points in the table of the section.
    kept: NDArray | None = None
    #: Other properties of the points, such as the chargeability.
    more: dict[str, NDArray] = field(default_factory=dict)
    #: The same properties in other sections that explain the data,
    #: one section in each row.
    drawn: dict[str, NDArray] = field(default_factory=dict)
    #: Area of the block of each point (m2), for a section of WATex.
    area: NDArray | None = None

    def select(self, keep: NDArray) -> Line:
        """Return the line with only these points."""
        parts = {
            n: getattr(self, n)[keep]
            for n in (
                "x",
                "depth",
                "resistivity",
                "row",
                "kept",
                "area",
            )
            if getattr(self, n) is not None
        }
        parts["more"] = {n: v[keep] for n, v in self.more.items()}
        parts["drawn"] = {n: v[:, keep] for n, v in self.drawn.items()}
        return Line(**{**vars(self), **parts})

    @property
    def elevation(self) -> NDArray:
        """Elevation of the points (m), or their height if flat."""
        if self.ground is None:
            return -self.depth
        return np.interp(self.x, *self.ground) - self.depth

    @property
    def step(self) -> float:
        """Usual distance between two points of a row (m)."""
        order = np.lexsort((self.x, self.row))
        gap = np.diff(self.x[order])
        same = np.diff(self.row[order]) == 0
        gap = gap[same & (gap > 1e-6)]
        return float(np.median(gap)) if len(gap) else 1.0

    @property
    def rows(self) -> tuple[NDArray, NDArray]:
        """Return the number and the usual depth of each row."""
        number = np.unique(self.row)
        depth = [np.median(self.depth[self.row == n]) for n in number]
        return number, np.array(depth)


def read_line(
    data: Any,
    source: str,
    *,
    topography: Any = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
    log: list[str],
) -> Line:
    """Return the points of a fitted section, a survey or a table."""
    if isinstance(data, pd.DataFrame) and set(_TABLE) <= set(
        data.rename(columns=columns or {})
    ):
        return _from_table(
            data.rename(columns=columns or {}), topography, log
        )
    name = Path(data).stem if isinstance(data, (str, Path)) else ""
    if not isinstance(data, (ERT, ElectricalSurvey)):
        data = read_ert(
            data, topography=topography, columns=columns, sheet=sheet
        )
        log += data.log
    elif topography is not None:
        raise ValidationError(
            "This line has its own topography, which its inversion "
            "needs too. Give it to read_ert, or to the fit of the ERT."
        )
    if isinstance(data, ElectricalSurvey):
        if source == "measured":
            return _from_survey(data, name, log)
        with current_tracker().stage("inversion"):
            data = ERT().fit(data)
        log.append(
            "The section was found with the usual settings of ERT, "
            f"with a misfit of {data.misfit_:.1f} %. Give a fitted "
            "ERT to choose them."
        )
    data._check_fitted()
    name = name or data._name
    if source == "measured":
        place = data.survey_.pseudo_position()
        return _measured(place, data.measured_, data.survey_, name)
    return _from_section(data, name)


def _from_table(
    data: pd.DataFrame, topography: Any, log: list[str]
) -> Line:
    names = [*_TABLE, *(["elevation"] if "elevation" in data else [])]
    table = data[names].apply(pd.to_numeric, errors="coerce")
    good = (table["resistivity"] > 0) & table.notna().all(axis=1)
    if not good.all():
        log.append(f"{(~good).sum()} row(s) without a value left out.")
    table = table[good]
    x, depth, rho = table[list(_TABLE)].to_numpy(dtype=float).T
    _check_size(len(x))
    if topography is not None:
        ground = check_ground(read_ground(topography))
    elif "elevation" in table:
        # The surface is as far above each point as its depth.
        top = (table["elevation"] + table["depth"]).groupby(table["x"])
        ground = top.median().rename("elevation").reset_index()
    else:
        ground = None
    return Line(
        x,
        depth,
        rho,
        _number_rows(depth),
        np.unique(x),
        (x, depth),
        None if ground is None else _hills(ground),
        "",
        "section",
        np.flatnonzero(good),
    )


def _from_survey(
    survey: ElectricalSurvey, name: str, log: list[str]
) -> Line:
    if "resistivity" not in survey.data:
        raise SurveyError(
            "This survey has no measurements. Add them with "
            "with_data(resistivity=...)."
        )
    good = (survey.data["resistivity"] > 0).to_numpy()
    if not good.all():
        log.append(
            f"{(~good).sum()} measurement(s) with a negative or zero "
            "resistivity were left out."
        )
        survey = survey.select(good)
    return _measured(
        survey.pseudo_position(),
        survey.data["resistivity"].to_numpy(),
        survey,
        name,
    )


def _measured(
    place: pd.DataFrame,
    value: NDArray,
    survey: ElectricalSurvey,
    name: str,
) -> Line:
    x, depth = place["x"].to_numpy(), place["depth"].to_numpy()
    _check_size(len(x))
    return Line(
        x,
        depth,
        np.asarray(value, dtype=float),
        _number_rows(depth),
        survey.electrodes["x"].to_numpy(),
        (x, depth),
        _hills(survey.topography),
        name,
        "measured",
    )


def _hills(ground: pd.DataFrame) -> tuple[NDArray, NDArray] | None:
    """Return the surface, or None if it is flat."""
    x, top = ground["x"].to_numpy(), ground["elevation"].to_numpy()
    return (x, top) if np.ptp(top) > 0 else None


def _from_section(ert: ERT, name: str) -> Line:
    """Return the blocks that the measurements describe."""
    place = ert.survey_.pseudo_position()
    zone = place["x"].to_numpy(), place["depth"].to_numpy()
    table = ert.section_
    x, depth = table["x"].to_numpy(), table["depth"].to_numpy()
    seen = _inside(x, depth, zone)
    _check_size(int(seen.sum()))
    mesh = ert.mesh_
    hills = np.ptp(mesh.elevation) > 0
    row = np.arange(len(table)) // (len(ert.blocks_.x) - 1)
    return Line(
        x[seen],
        depth[seen],
        table["resistivity"].to_numpy()[seen],
        row[seen],
        ert.survey_.electrodes["x"].to_numpy(),
        zone,
        (mesh.x, mesh.elevation) if hills else None,
        name,
        "section",
        np.flatnonzero(seen),
    )


def _check_size(count: int) -> None:
    if count < _FEWEST:
        raise SurveyError(
            f"{count} points are not enough to know what is usual. "
            f"At least {_FEWEST} are needed."
        )


def _number_rows(depth: NDArray) -> NDArray:
    """Number the depths, with those that are almost equal together."""
    return np.unique(depth.round(2), return_inverse=True)[1].ravel()


def _inside(
    x: NDArray, depth: NDArray, zone: tuple[NDArray, NDArray]
) -> NDArray:
    side, down = zone
    place = np.column_stack([side, down])
    top = [[side.min(), 0.0], [side.max(), 0.0]]
    place = np.vstack([top, place])
    hull = Border(place[ConvexHull(place).vertices])
    return hull.contains_points(np.column_stack([x, depth]))


def usual_values(line: Line, value: NDArray) -> pd.DataFrame:
    """Return the middle value of each depth.

    A short row takes the points of its neighbors too: the few points
    of the last ones can all be in the same anomaly.
    """
    number, depth = line.rows
    index = np.searchsorted(number, line.row)
    middle = []
    for i in range(len(number)):
        for reach in range(len(number)):
            near = value[np.abs(index - i) <= reach]
            if len(near) >= _ENOUGH:
                break
        middle.append(np.median(near))
    return pd.DataFrame({"depth": depth, "value": middle})


def make_features(line: Line, value: NDArray) -> NDArray:
    """Return the value, and its change down and to the right."""
    down, right = np.zeros((2, len(value)))
    above: tuple[NDArray, NDArray] | None = None
    for number in np.unique(line.row):
        row = np.flatnonzero(line.row == number)
        # Repeated measurements count as one, at their mean.
        x, place = np.unique(line.x[row].round(3), return_inverse=True)
        place = place.ravel()
        mean = np.bincount(place, value[row]) / np.bincount(place)
        if len(x) > 1:
            step = -np.diff(mean)
            # The last point has no neighbor on its right.
            right[row] = np.append(step, step[-1])[place]
        if above is not None:
            down[row] = value[row] - np.interp(line.x[row], *above)
        above = x, mean
    return np.column_stack([value, down, right])


def join_zones(line: Line, table: pd.DataFrame) -> pd.DataFrame:
    """Join the anomalies that touch, the strongest zone first."""
    columns = [
        *("x_from", "x_to", "depth_from", "depth_to"),
        *("points", "score", "resistivity", "ratio"),
    ]
    picked = np.flatnonzero(table["anomaly"].to_numpy())
    rows = []
    if len(picked):
        number, _ = line.rows
        level = np.searchsorted(number, line.row[picked])
        place = np.column_stack([line.x[picked] / line.step, level])
        pairs = KDTree(place).query_pairs(1.5, output_type="ndarray")
        links = coo_array(
            (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
            shape=(len(picked), len(picked)),
        )
        _, group = connected_components(links, directed=False)
        for one in np.unique(group):
            part = table.iloc[picked[group == one]]
            if len(part) < 2:
                continue
            rows.append(
                [
                    part["x"].min(),
                    part["x"].max(),
                    part["depth"].min(),
                    part["depth"].max(),
                    len(part),
                    part["score"].mean(),
                    np.exp(np.log(part["resistivity"]).mean()),
                    np.exp(np.log(part["ratio"]).mean()),
                ]
            )
    zones = pd.DataFrame(rows, columns=columns)
    weight = zones["points"] * zones["score"]
    zones = zones.iloc[np.argsort(-weight.to_numpy(dtype=float))]
    zones.index = pd.RangeIndex(1, len(zones) + 1, name="zone")
    return zones
