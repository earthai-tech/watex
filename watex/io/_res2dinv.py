"""Read the files of Res2dinv, with all their parts."""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from ..api.typing import NDArray
from ..exceptions import SurveyError, WatexWarning
from ..survey import ElectricalSurvey, Water

__all__ = ["Res2dinvFile", "read_res2dinv"]

_NAN = float("nan")
_GENERAL = 11
# Res2dinv number of an array: its positions a, b, m and n, for the
# first electrode at 0, a dipole s and a separation n.
_ARRAYS = {
    1: ("Wenner", lambda s, n: (0, 3 * s, s, 2 * s)),
    2: ("pole-pole", lambda s, n: (0, _NAN, s, _NAN)),
    3: (
        "dipole-dipole",
        lambda s, n: (s, 0, s + n * s, 2 * s + n * s),
    ),
    4: ("Wenner beta", lambda s, n: (s, 0, 2 * s, 3 * s)),
    5: ("Wenner gamma", lambda s, n: (0, 2 * s, s, 3 * s)),
    6: ("pole-dipole", lambda s, n: (0, _NAN, n * s, n * s + s)),
    7: (
        "Wenner-Schlumberger",
        lambda s, n: (0, 2 * n * s + s, n * s, n * s + s),
    ),
    8: ("equatorial dipole-dipole", lambda s, n: (0, 0, s, s)),
    10: (
        "offset pole-dipole",
        lambda s, n: (0, _NAN, n * s, n * s + s),
    ),
}
_WITHOUT_N = (1, 2, 4, 5, 8)
# These arrays have electrodes beside the line, at the distance that
# the file gives.
_BESIDE = {8: ("b", "n"), 10: ("a",)}
# Electrodes in boreholes: True if the values are resistances.
_BOREHOLES = {12: False, 13: True}
# Two heights at one place that differ by less than this part of the
# electrode spacing are the same electrode.
_SAME = 0.05
# With a weight of 1, Res2dinv lets a known region change as the rest.
_FREE = 0.5
# How well the resistivity of the water is known, as a part of it.
_WATER = 0.05
# Part of the voltage that a remote electrode can change, before the
# person must know it.
_REMOTE = 0.2


@dataclass
class Res2dinvFile:
    """What a file says.

    Attributes
    ----------
    table : DataFrame
        The measurements, for :class:`~watex.ElectricalSurvey`.
    ground : DataFrame or None
        ``x`` and ``elevation`` of points of the ground.
    tape : bool
        The distances of the electrodes follow the slope.
    ground_tape : bool
        Those of the points of the ground too.
    frequency : float or None
        Frequency of the current (Hz).
    known : dict
        ``zones`` and ``borders``, as in ``SectionSettings``, and
        ``water``.
    coordinates : DataFrame or None
        Places on the Earth of some points of the line.
    dates : dict
        For a file with several dates: the resistivity, or the
        resistance, at each one. 0 is a missing measurement.
    under_water : bool
        The apparent resistivity already counts the water: that of a
        uniform ground is right only if the water is the same.
    log : list of str
        What was understood.
    """

    table: pd.DataFrame
    ground: pd.DataFrame | None = None
    tape: bool = False
    ground_tape: bool = False
    frequency: float | None = None
    known: dict[str, list[Any]] = field(default_factory=dict)
    coordinates: pd.DataFrame | None = None
    dates: dict[str, NDArray] = field(default_factory=dict)
    under_water: bool = False
    log: list[str] = field(default_factory=list)


class _Lines:
    """The lines of a file, read one after the other."""

    def __init__(self, lines: list[str]) -> None:
        self.lines, self.at = lines, 0

    def next(self) -> str:
        """Return a line and go to the one after."""
        self.at += 1
        return self.lines[self.at - 1]

    def numbers(self) -> list[float]:
        return _numbers(self.next())

    def count(self) -> int:
        return int(self.numbers()[0])

    def flag(self) -> int:
        """Return a number, or 0 at the end of the file."""
        self.skip_empty()
        return self.count() if self.at < len(self.lines) else 0

    def skip_empty(self) -> None:
        while self.at < len(self.lines) and not self.lines[self.at]:
            self.at += 1

    def says(self, *words: str) -> bool:
        """Tell if the next line begins with one of these words."""
        if self.at >= len(self.lines):
            return False
        return self.lines[self.at].lower().startswith(words)

    def points(self, count: int, size: int = 2) -> NDArray:
        rows = [self.numbers()[:size] for _ in range(count)]
        out = np.array(rows, dtype=float)
        if out.shape != (count, size):
            raise ValueError("a list of points is not complete")
        return out


def read_res2dinv(path: Path) -> Res2dinvFile:
    """Read a file: IP, errors, dates, topography, known ground."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = _Lines([line.strip() for line in text.splitlines()])
    try:
        return _parse(lines)
    except (IndexError, ValueError) as error:
        if isinstance(error, SurveyError):
            raise
        raise SurveyError(
            f"{path.name!r} does not follow the Res2dinv format: "
            f"{error}."
        ) from error


def _parse(lines: _Lines) -> Res2dinvFile:
    log: list[str] = []
    # Title and spacing.
    lines.next()
    unit = lines.numbers()[0]
    kind = lines.count()
    resistance, remote, exact = False, {}, True
    array, aside = kind, 0.0
    if kind == _GENERAL:
        array = lines.count()
        if array == 8:
            raise SurveyError(
                "The general format of Res2dinv does not say which "
                "electrodes of an equatorial dipole-dipole are "
                "beside the line. Write the file with the array "
                "number 8, or as a table with the columns a_aside, "
                "b_aside, m_aside and n_aside."
            )
        if array in _BESIDE:
            aside = lines.numbers()[0]
        # A line of text, then 0 or 1.
        lines.next()
        resistance = lines.count() == 1
        if lines.says("type of geometric"):
            lines.next()
            lines.next()
    elif kind in _BOREHOLES:
        resistance = _BOREHOLES[kind]
    elif kind not in _ARRAYS:
        names = ", ".join(f"{k} ({v[0]})" for k, v in _ARRAYS.items())
        raise SurveyError(
            f"Array number {kind} of Res2dinv is not read yet. WATex "
            f"reads {names}, {_GENERAL} (general), and 12 and 13 "
            "(boreholes)."
        )
    else:
        if kind in _BESIDE:
            aside = lines.numbers()[0]
        if lines.says("remote electrode"):
            remote, exact = _read_remote(lines)
        if lines.says("type of measurement"):
            lines.next()
            resistance = lines.count() == 1
    count = lines.count()
    # In a general file, 1 is for horizontal distances and 2 for those
    # of a tape. Elsewhere they are always those of a tape.
    place_kind = lines.count()
    # 11 is a chargeability in several windows of time.
    ip = lines.count()
    polarized, several = ip in (1, 11), ip == 11
    name = title = ""
    window: list[float] = []
    if polarized:
        name, title = lines.next().lower(), lines.next().lower()
        window = lines.numbers()
    holes = _read_boreholes(lines) if kind in _BOREHOLES else None
    names = _read_dates(lines) if lines.says("time seq") else []
    errors = lines.says("error estimate")
    if errors:
        # The errors have the unit of the data.
        for _ in range(3):
            lines.next()
    if names and (polarized or errors):
        raise SurveyError(
            "This file has several dates, with a polarization or "
            "errors. WATex reads the dates of the resistivity only. "
            "Write one file for each date."
        )
    if holes and lines.says("measured"):
        lines.next()
    rows = [
        _numbers(line)
        for line in lines.lines[lines.at : lines.at + count]
    ]
    # Between boreholes, 2, 3 or 4 electrodes can measure.
    most = 3 if holes else 2
    if len(rows) < count or len({len(r) for r in rows if r}) > most:
        raise SurveyError(
            f"The file announces {count} measurements, but they could "
            "not all be read."
        )
    lines.at += count
    hill, under = None, None
    if holes:
        place, values, under = _between_boreholes(rows, unit, holes)
    elif kind == _GENERAL:
        place, values, hill = _general(rows, unit)
    else:
        place, values = _usual(rows, kind, place_kind == 1)
    table = pd.DataFrame(place, columns=list("abmn"))
    if under is not None:
        for i, pole in enumerate("abmn"):
            table[f"{pole}_depth"] = under[:, i]
    if aside:
        for pole in _BESIDE[array]:
            table[f"{pole}_aside"] = aside
        log.append(
            f"This array has electrodes {aside:g} m beside the line. "
            "The calculation counts it."
        )
    value = "resistance" if resistance else "resistivity"
    table[value] = values[:, 0]
    if remote and not resistance:
        _use_remote(table, remote, exact, log)
    out = Res2dinvFile(table, log=log)
    if names:
        if values.shape[1] < len(names):
            raise ValueError("a date has no measurement")
        out.dates = {one: values[:, i] for i, one in enumerate(names)}
    at_value = 1
    if errors:
        size = np.abs(values[:, 0])
        table["error"] = np.maximum(values[:, 1], 1e-6 * size) / size
        at_value = 2
    if several:
        window = _join_windows(values, at_value, window, log)
    if polarized:
        _add_polarization(
            table, values[:, at_value], name, title, window, log
        )
        if errors and not several and values.shape[1] > at_value + 1:
            size = _size_of_unit(name, title, window)
            for ip in {"phase", "chargeability"} & set(table):
                if size:
                    table[f"{ip}_error"] = (
                        values[:, at_value + 1] * size
                    )
    # For a phase, the second number is the frequency.
    spectral = "phase" in table and len(window) > 1 and window[1] > 0
    out.frequency = window[1] if spectral else None
    out.tape = kind != _GENERAL or place_kind == 2
    if holes:
        out.tape = False
    _read_end(lines, out)
    if holes and holes.hill is not None:
        out.ground, out.ground_tape = holes.hill, holes.tape
    if out.ground is None and hill is not None:
        out.ground, out.tape = hill, False
        log.append(
            "The elevations written beside the electrodes were read."
        )
    return out


@dataclass
class _Boreholes:
    """The electrodes that a file with boreholes announces."""

    surface: NDArray
    under: NDArray
    hill: pd.DataFrame | None
    tape: bool


def _read_boreholes(lines: _Lines) -> _Boreholes:
    """Read the electrodes on the ground and in each borehole."""
    hills = tape = False
    if lines.says("topography"):
        lines.next()
        lines.next()
        hills = True
        if lines.count() != 0:
            raise SurveyError(
                "The depths of the boreholes of this file do not "
                'start at the ground. WATex reads a "Topography '
                'information mode" of 0 only.'
            )
        if lines.says("type of x"):
            lines.next()
            tape = lines.count() == 2
    if not lines.says("surface"):
        raise ValueError("the list of the surface electrodes")
    lines.next()
    surface = lines.points(lines.count())
    count = 2
    if lines.says("number of boreholes"):
        lines.next()
        count = lines.count()
    if lines.says("inclined"):
        lines.next()
    under = []
    for number in range(1, count + 1):
        if not lines.says("borehole"):
            raise ValueError(f"the electrodes of borehole {number}")
        lines.next()
        under.append(lines.points(lines.count()))
    hill = None
    if hills:
        hill = pd.DataFrame(surface, columns=["x", "elevation"])
        hill = hill.sort_values("x", ignore_index=True)
    return _Boreholes(surface, np.vstack(under), hill, tape)


def _between_boreholes(
    rows: list[list[float]], unit: float, holes: _Boreholes
) -> tuple[NDArray, NDArray, NDArray]:
    """Read lines: count, x and depth of each electrode, values."""
    place, height, values = _electrodes(rows)
    near = np.isfinite(place)
    points = np.column_stack([place[near], height[near]])

    def listed(points: NDArray, known: NDArray) -> NDArray:
        if not len(known):
            return np.zeros(len(points), dtype=bool)
        return cKDTree(known).query(points)[0] < 1e-3 * unit

    # An electrode on a hill is written with its elevation.
    on_top = listed(points, holes.surface) | (points[:, 1] == 0)
    on_top &= ~listed(points, holes.under) | (points[:, 1] == 0)
    deep = np.where(on_top, 0.0, points[:, 1])
    if (deep <= 0).all():
        # Some programs count downward with a minus sign.
        deep = -deep
    under = np.full(place.shape, np.nan)
    under[near] = deep
    return place, values, under


def _read_dates(lines: _Lines) -> list[str]:
    """Read the names of the dates of a time-lapse file."""
    lines.next()
    lines.next()
    count = lines.count()
    lines.next()
    unit = lines.next()
    times = [0.0]
    for _ in range(count - 1):
        lines.next()
        times.append(lines.numbers()[0])
    if len(set(times)) < count:
        # Some files repeat the same interval.
        return [f"date {i}" for i in range(1, count + 1)]
    return [f"{time:g} {unit}" for time in times]


def _read_remote(
    lines: _Lines,
) -> tuple[dict[str, NDArray], bool]:
    """Read where B and N are, when they are not very far."""
    lines.next()
    places = {}
    while lines.says("c2", "p2"):
        name = "b" if lines.says("c2") else "n"
        lines.next()
        places[name] = np.array(lines.numbers()[:2])
        if len(places[name]) != 2:
            raise ValueError("a remote electrode needs x and y")
    exact = not lines.says("approx")
    if lines.says("approx", "exact"):
        lines.next()
    return places, exact


def _use_remote(
    table: pd.DataFrame,
    remote: dict[str, NDArray],
    exact: bool,
    log: list[str],
) -> None:
    """Take B and N as infinite, with the right resistivity."""
    ideal = ElectricalSurvey(table[[*"abmn"]]).geometric_factor
    extra = np.zeros(len(table))
    # The voltage is that of A minus that of B, at M and then at N.
    for source, probe, sign in (("b", "m", -1), ("b", "n", 1)):
        if source in remote and table[probe].notna().all():
            extra += sign / _away(table[probe], remote[source])
    if "n" in remote:
        extra -= 1 / _away(table["a"], remote["n"])
        if "b" in remote:
            extra += 1 / np.linalg.norm(remote["b"] - remote["n"])
    effect = np.abs(extra * ideal / (2 * np.pi))
    if effect.max() >= 1:
        raise SurveyError(
            "The remote electrodes of this file are so close that "
            "some voltages have the wrong sign. WATex can not use "
            "this line yet."
        )
    if not exact:
        true = 2 * np.pi / (2 * np.pi / ideal + extra)
        table["resistivity"] *= true / ideal
        log.append(
            "The apparent resistivity was calculated as if the "
            "remote electrodes were infinitely far. It was corrected "
            f"for their true places, by up to {effect.max():.0%}."
        )
    names = " and ".join(sorted(remote)).upper()
    note = (
        f"The section is calculated with {names} infinitely far. "
        f"They change the voltage by up to {effect.max():.1%} on a "
        "uniform ground, which the resistivity already counts."
    )
    log.append(note)
    if effect.max() > _REMOTE:
        warnings.warn(
            f"{note} This is a lot: the deep part of the section is "
            "less sure.",
            WatexWarning,
            stacklevel=6,
        )


def _away(place: pd.Series, point: NDArray) -> NDArray:
    """Return the distance of places of the line to a point."""
    return np.hypot(place.to_numpy() - point[0], point[1])


def _read_end(lines: _Lines, out: Res2dinvFile) -> None:
    """Read what follows the measurements.

    In order: the topography, the coordinates, the known regions, the
    water, the known limits. Most files stop before the end, and some
    programs write their own lines there: the measurements are good
    even if this part is not.
    """
    log = out.log
    try:
        apart = lines.says("topography")
        if apart:
            lines.next()
        first = _read_ground(lines, out)
        if apart and not lines.says("global", "number of coord"):
            # The usual place of the topography, which is empty.
            lines.flag()
        if lines.says("global", "number of coord"):
            _read_coordinates(lines, out)
        _check_first(first, out)
        zones: list[dict[str, Any]] = []
        borders: list[list[tuple[float, float]]] = []
        # The first ones are kept if the next ones are not understood.
        out.known = {"zones": zones, "borders": borders}
        for _ in range(lines.flag()):
            zones.append(_read_region(lines))
        if zones:
            log.append(
                f"{len(zones)} known region(s) of the file will be "
                "used by the inversion."
            )
        _read_water(lines, out)
        lines.skip_empty()
        if lines.says("sharp"):
            borders += _read_limits(lines)
            log.append(
                "The known limits between layers of the file will be "
                "used: nothing is smoothed across them."
            )
    except (IndexError, ValueError) as error:
        log.append(
            "The end of the file, after the measurements, was not all "
            f"understood ({error}). Check the topography and the "
            "known regions, if it has some."
        )
    out.known = {k: v for k, v in out.known.items() if v}


def _read_ground(lines: _Lines, out: Res2dinvFile) -> int:
    """Read the topography. Return the point of the first electrode."""
    flag = lines.flag()
    if flag not in (1, 2):
        return 0
    count = lines.count()
    if not count:
        return 0
    points = lines.points(count)
    out.ground = pd.DataFrame(points, columns=["x", "elevation"])
    # With 2, the points were measured with a tape on the slope too.
    out.ground_tape = flag == 2
    return lines.flag()


def _check_first(first: int, out: Res2dinvFile) -> None:
    """Compare the topography with the place of the first electrode."""
    if out.ground is None or not 0 < first <= len(out.ground):
        return
    start = float(np.nanmin(out.table[[*"abmn"]].to_numpy()))
    point = float(out.ground["x"].iloc[first - 1])
    if abs(start - point) > 1e-3 * max(1, np.ptp(out.ground["x"])):
        out.log.append(
            f"The file says that the first electrode is at the point "
            f"{first} of the topography, at {point:g} m, but it is at "
            f"{start:g} m. The distances were used as they are "
            "written: check them."
        )


def _read_coordinates(lines: _Lines, out: Res2dinvFile) -> None:
    if lines.says("global"):
        lines.next()
    lines.next()
    count = lines.count()
    lines.next()
    points = lines.points(count, 3)
    degrees = (np.abs(points[:, 1]) <= 180).all() and (
        np.abs(points[:, 2]) <= 90
    ).all()
    names = (
        ["longitude", "latitude"]
        if degrees
        else ["easting", "northing"]
    )
    out.coordinates = pd.DataFrame(points, columns=["x", *names])
    out.log.append(
        f"The file has the coordinates of {count} points of the line: "
        "see `coordinates`."
    )


def _read_region(lines: _Lines) -> dict[str, Any]:
    """Read a rectangle or a triangle whose resistivity is known."""
    shape = lines.next()[:1].upper()
    zone: dict[str, Any] = {}
    if shape == "R":
        (left, top), (right, bottom) = lines.points(2)
        zone["x"] = (float(left), float(right))
        zone["depth"] = (float(top), float(bottom))
    elif shape == "T":
        corners = lines.points(3)
        zone["corners"] = [tuple(p) for p in corners.tolist()]
    else:
        raise ValueError(f"unknown shape {shape!r} of a region")
    zone["resistivity"] = lines.numbers()[0]
    weight = max(lines.numbers()[0], 1.0)
    # Res2dinv makes the region change less when the weight is large.
    zone["error"] = _FREE / weight
    return zone


def _read_water(lines: _Lines, out: Res2dinvFile) -> None:
    """Read the water over the electrodes, or under them."""
    zones, borders = out.known["zones"], out.known["borders"]
    log = out.log
    kind = lines.flag()
    if kind == 1:
        rho = lines.numbers()
        level = rho[3] if len(rho) > 3 else lines.numbers()[0]
        usual = lines.flag() if len(rho) <= 3 else 1
        water = Water(rho[0], level)
        out.known["water"] = water
        out.under_water = usual == 0
        ground = out.ground
        if ground is None:
            ground = pd.DataFrame({"x": [0.0], "elevation": [0.0]})
        deep = water.depth(ground["x"], ground["elevation"])
        if not deep.any():
            del out.known["water"]
            log.append(
                f"The file has water with a level of {level:g} m, but "
                "all the ground is higher: it was not used."
            )
            return
        log.append(
            f"The electrodes were under up to {deep.max():.3g} m of "
            f"water, of {water.resistivity:g} ohm.m. The calculation "
            "counts it, and the section begins at the bottom of the "
            "water."
        )
        place = out.table[[*"abmn"]].to_numpy()
        ends = np.nanmin(place), np.nanmax(place)
        if len(rho) == 3 and (rho[1] > ends[0] or rho[2] < ends[1]):
            log.append(
                f"The file says that the water goes from {rho[1]:g} "
                f"to {rho[2]:g} m only. As Res2dinv, WATex puts water "
                f"over all the ground below {level:g} m. Give the "
                "ends to `with_water` if some of it is dry."
            )
    elif kind == 3:
        lines.next()
        rho = lines.numbers()[0]
        lines.next()
        surface = lines.numbers()[0]
        points = lines.points(lines.count())
        lines.flag()
        x, depth = points[:, 0], surface - points[:, 1]
        if (np.diff(x) <= 0).any() or (depth < 0).any():
            raise ValueError("the bottom of the water is not in order")
        bottom = list(zip(x.tolist(), depth.tolist(), strict=True))
        # The water goes on after the last electrodes.
        reach = 10 * (x[-1] - x[0])
        bottom = [
            (bottom[0][0] - reach, bottom[0][1]),
            *bottom,
            (bottom[-1][0] + reach, bottom[-1][1]),
        ]
        zones.append(
            {
                "resistivity": rho,
                "corners": [
                    (bottom[0][0], -1.0),
                    *bottom,
                    (bottom[-1][0], -1.0),
                ],
                "error": _WATER,
                "sharp": True,
            }
        )
        borders.append(bottom)
        log.append(
            "The electrodes floated on water. The depths of the "
            f"bottom and the {rho:g} ohm.m of the water will be used "
            "by the inversion."
        )


def _read_limits(lines: _Lines) -> list[list[tuple[float, float]]]:
    """Read limits between layers, from a borehole or seismics."""
    lines.next()
    lines.next()
    out = []
    for _ in range(lines.count()):
        # Its number, "Boundary type", its type, "Group weight", a
        # weight that Res2dinv does not use, "Number of points".
        for _ in range(6):
            lines.next()
        count = lines.count()
        lines.next()
        points = lines.points(count)
        out.append([tuple(p) for p in points.tolist()])
    return out


def _join_windows(
    values: NDArray, at: int, window: list[float], log: list[str]
) -> list[float]:
    """Put the mean of the windows of time in the first column.

    The line has their number, the delay, and the length of each.
    """
    count = int(window[0])
    length = np.array(window[2 : 2 + count])
    parts = values[:, at : at + count]
    if count < 1 or parts.shape[1] != count or len(length) != count:
        raise ValueError("the windows of time do not agree")
    values[:, at] = parts @ length / length.sum()
    log.append(
        f"The chargeability is the mean of {count} windows of time, "
        f"{length.sum():g} s in all. Long windows count more."
    )
    return [window[1], float(length.sum())]


def _general(
    rows: list[list[float]], unit: float
) -> tuple[NDArray, NDArray, pd.DataFrame | None]:
    """Read lines: count, x and z of each electrode, then values."""
    place, height, values = _electrodes(rows)
    near = np.isfinite(place)
    hill = pd.DataFrame({"x": place[near], "elevation": height[near]})
    hill = hill.drop_duplicates().sort_values("x", ignore_index=True)
    heights = hill.groupby("x")["elevation"]
    apart = heights.max() - heights.min()
    if apart.max() > _SAME * unit:
        raise SurveyError(
            f"At {apart.idxmax():g} m, this file has electrodes at "
            "several depths, as in a borehole. Write it with the "
            "array number 12 of Res2dinv, or as a table with the "
            "columns a_depth, b_depth, m_depth and n_depth."
        )
    hill = heights.mean().reset_index()
    if np.ptp(hill["elevation"]) == 0:
        hill = None
    return place, values, hill


def _electrodes(
    rows: list[list[float]],
) -> tuple[NDArray, NDArray, NDArray]:
    """Return x and z of a, b, m and n, and the values."""
    place = np.full((len(rows), 4), np.nan)
    height = place.copy()
    order = {2: (0, 2), 3: (0, 2, 3), 4: (0, 1, 2, 3)}
    values = []
    for i, row in enumerate(rows):
        n = int(row[0])
        if n not in order:
            raise SurveyError(
                f"Measurement {i} has {n} electrodes. Expected 2 to 4."
            )
        place[i, order[n]] = row[1 : 1 + 2 * n : 2]
        height[i, order[n]] = row[2 : 1 + 2 * n : 2]
        values.append(row[1 + 2 * n :])
    return place, height, np.array(values, dtype=float)


def _usual(
    rows: list[list[float]], kind: int, middle: bool
) -> tuple[NDArray, NDArray]:
    """Read lines: position, dipole, separation if any, values."""
    table = np.array(rows, dtype=float)
    first, dipole = table[:, 0], table[:, 1]
    n = np.ones(len(table))
    values = table[:, 2:]
    if kind not in _WITHOUT_N:
        n, values = table[:, 2], table[:, 3:]
    place = np.column_stack(
        np.broadcast_arrays(*_ARRAYS[kind][1](dipole, np.abs(n)))
    ).astype(float)
    # A negative separation is a line measured the other way.
    place[n < 0] *= -1
    start = np.nanmin(place, axis=1)
    if middle:
        start = (start + np.nanmax(place, axis=1)) / 2
    return place + (first - start)[:, None], values


def _size_of_unit(name: str, unit: str, window: list[float]) -> float:
    """Return what multiplies the errors of the IP, or 0 if unknown."""
    if "mrad" in unit or "phase" in name:
        return 1.0
    if "metal factor" in name or name.strip() == "mf":
        return 0.0
    if "mv/v" in unit.replace(" ", ""):
        return 1.0
    if unit.startswith("ms") and len(window) > 1 and window[1] > 0:
        return 1 / window[1]
    return 0.0


def _add_polarization(
    table: pd.DataFrame,
    values: NDArray,
    name: str,
    unit: str,
    window: list[float],
    log: list[str],
) -> None:
    if "mrad" in unit or "phase" in name:
        # Res2dinv counts a polarized ground as positive.
        table["phase"] = -values
        log.append(
            "The sign of the phase was changed: in WATex it is "
            "negative for a polarized ground."
        )
        return
    if "metal factor" in name or name.strip() == "mf":
        if "resistivity" not in table:
            log.append(
                "The metal factor was not read: it needs the apparent "
                "resistivity, and this file gives resistances."
            )
            return
        part = values * table["resistivity"].to_numpy() / 1000
        if unit.startswith("ms"):
            name, values = "chargeability", part
        else:
            # The part is that of the resistivity at the high
            # frequency, and the file has the other one.
            root = np.sqrt(np.fmax(1 + part / 25, 0))
            name, values = "percent frequency effect", 50 * (root - 1)
        log.append(
            f"The metal factor was changed back to a {name}, with the "
            "formula of the manual of Res2dinv."
        )
    if "mv/v" in unit.replace(" ", ""):
        table["chargeability"] = values
        return
    if unit.startswith("ms") and len(window) > 1 and window[1] > 0:
        # The file gives the area under the decay curve: its mean
        # height is this area divided by the length of the window.
        table["chargeability"] = values / window[1]
        log.append(
            "The chargeability was changed from ms to mV/V with the "
            f"window of {window[1]:g} s written in the file."
        )
        return
    if "frequency effect" in name or name.strip() == "pfe":
        # Of the voltage at the high frequency.
        table["chargeability"] = 1000 * values / (100 + values)
        log.append(
            "The frequency effect was changed from % to a "
            "chargeability in mV/V. It is the part between the two "
            "frequencies of the instrument, so a little less than "
            "the whole chargeability."
        )
        return
    log.append(
        f"The column {name!r} ({unit}) was not read. WATex reads a "
        "phase in mrad, a chargeability in mV/V or ms, and a "
        "frequency effect in %, and a metal factor."
    )


def _numbers(line: str) -> list[float]:
    return [float(part) for part in re.split(r"[,;\s]+", line) if part]
