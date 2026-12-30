"""Read and write the files of Res3dinv, with all their parts."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from ..api.typing import NDArray
from ..exceptions import SurveyError
from ..mesh import KnownVolume
from ..survey import SiteSurvey, Tank, Water
from ..survey._survey import FAR, POLES
from ._res2dinv import (
    _FREE,
    _WATER,
    _add_polarization,
    _join_windows,
    _Lines,
    _numbers,
)

__all__ = ["read_res3dinv", "write_res3dinv"]

_GENERAL, _VECTOR, _NOTHING = 11, 16, 0
_BOREHOLES = {12: False, 13: True}
# Order of the electrodes in a line of the file, for their number.
_ORDER = {2: "am", 3: "amn", 4: "abmn"}
# Electrodes of each array of Res3dinv.
_POLES = {2: 2, 6: 3, 10: 3}
_ARRAYS = (1, 2, 3, 4, 5, 6, 7, 8, 10, 15)
# Two electrodes nearer than this part of the spacing are the same.
_SAME = 0.02
# A map that is stretched more than this is not a true map.
_STRETCH = 0.02


@dataclass
class _File:
    """What a file says, before the survey is made."""

    lines: list[NDArray] = field(default_factory=list)
    table: pd.DataFrame | None = None
    rows: NDArray | None = None
    place: NDArray | None = None
    points: NDArray | None = None
    buried: bool = False
    remote: dict[str, NDArray] = field(default_factory=dict)
    exact: bool = True
    resistance: bool = False
    linear: bool = False
    factor: NDArray | None = None
    hills: NDArray | None = None
    casings: NDArray | None = None
    tank: Tank | None = None
    water: Water | None = None
    surface_factor: bool = True
    zones: list[KnownVolume] = field(default_factory=list)
    borders: list[NDArray] = field(default_factory=list)
    turn: tuple[NDArray, NDArray] | None = None
    dates: dict[str, NDArray] = field(default_factory=dict)
    log: list[str] = field(default_factory=list)


def read_res3dinv(path: Path) -> tuple[SiteSurvey, dict[str, NDArray]]:
    """Read a file, and the resistances of its dates if it has some."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = _Lines([line.strip() for line in text.splitlines()])
    try:
        return _make(_parse(lines))
    except (IndexError, ValueError) as error:
        if isinstance(error, SurveyError):
            raise
        raise SurveyError(
            f"{path.name!r} does not follow the Res3dinv format, near "
            f"line {lines.at}: {error}."
        ) from error


def is_res3dinv(path: Path) -> bool:
    """Tell if a file has two sizes of a grid after its title."""
    with open(path, encoding="utf-8", errors="replace") as file:
        head = [file.readline().strip() for _ in range(5)]
    try:
        sizes = _numbers(head[1])
        if len(sizes) == 2:
            return all(v == int(v) and v > 0 for v in sizes)
        # In a file of Res2dinv, the array is there.
        count = _numbers(head[2])
        if len(sizes) != 1 or len(count) != 1:
            return False
        if not (sizes[0] > 1 and count[0] == int(count[0]) > 1):
            return False
        words = head[3].lower()
        if words.startswith(("nonuniform", "trapez")):
            return True
        # Two spacings, then the array: in Res2dinv, the number of
        # measurements and two flags.
        return len(_numbers(head[3])) >= 1 and sizes[0] == int(
            sizes[0]
        )
    except (ValueError, IndexError):
        return False


def _read_many(lines: _Lines, count: int) -> NDArray:
    """Read numbers that can fill several lines."""
    out: list[float] = []
    while len(out) < count:
        out += lines.numbers()
    if len(out) != count:
        raise ValueError(f"{count} numbers are expected")
    return np.array(out)


def _parse(lines: _Lines) -> _File:
    out = _File()
    lines.next()
    sizes = lines.numbers()
    if len(sizes) == 1:
        sizes += lines.numbers()
    east, north = (int(v) for v in sizes[:2])
    if lines.says("nonuniform", "non-uniform", "non uniform"):
        lines.next()
        for count in (east, north):
            lines.next()
            out.lines.append(_read_many(lines, count))
    elif lines.says("trapez"):
        out.points = _read_trapezes(lines, east, north)
    else:
        steps = lines.numbers()
        if len(steps) == 1:
            steps += lines.numbers()
        out.lines = [
            np.arange(count) * step
            for count, step in zip((east, north), steps, strict=False)
        ]
    if out.points is not None:
        lines.next()
        kind = lines.count()
        out.linear = kind == 1
        user = kind == 2
    else:
        user = False
    number = lines.count()
    array = number
    if number == _GENERAL:
        array = lines.count()
        lines.next()
        kind = lines.count()
        if array == _VECTOR:
            if kind != 0:
                raise SurveyError(
                    "This vector array gives an amplitude and a "
                    "ratio. Write it with the two resistances."
                )
            kind = 1
        out.resistance = kind == 1
    elif number in _BOREHOLES:
        out.resistance = _BOREHOLES[number]
        out.buried = True
        out.points = _read_boreholes(lines)
    elif number not in _ARRAYS:
        raise SurveyError(
            f"The array number {number} of Res3dinv is not known."
        )
    _read_options(lines, out)
    _read_rows(lines, out, number, array, user)
    _read_end(lines, out)
    return out


def _read_trapezes(lines: _Lines, east: int, north: int) -> NDArray:
    lines.next()
    if lines.says("location"):
        lines.next()
    out = []
    for _ in range(north):
        if lines.says("line"):
            lines.next()
        out.append(lines.points(east, 3))
    points = np.vstack(out)
    return np.column_stack([points, np.zeros(len(points))])


def _read_boreholes(lines: _Lines) -> NDArray:
    lines.next()
    out = []
    for _ in range(lines.count()):
        lines.next()
        out.append(lines.points(lines.count(), 3))
    points = np.vstack(out)
    # Their z is the depth. The topography comes later.
    return np.column_stack(
        [points[:, :2], np.full(len(points), np.nan), points[:, 2]]
    )


def _read_options(lines: _Lines, out: _File) -> None:
    """Read what can be between the array and the measurements."""
    while True:
        if lines.says("remote"):
            lines.next()
            while lines.says("c2", "p2"):
                name = "b" if lines.says("c2") else "n"
                lines.next()
                if lines.says("location"):
                    lines.next()
                out.remote[name] = np.array(lines.numbers()[:3])
            out.exact = not lines.says("approx")
            if lines.says("approx", "exact"):
                lines.next()
        elif lines.says("tank"):
            lines.next()
            if lines.says("boundary"):
                lines.next()
            walls = []
            for _ in range(3):
                lines.next()
                walls.append(lines.numbers())
            out.tank = Tank(walls[0], walls[1], abs(walls[2][-1]))
        elif lines.says("long"):
            _read_casings(lines, out)
        elif lines.says("point electrodes"):
            _read_electrodes(lines, out)
        else:
            return


def _read_casings(lines: _Lines, out: _File) -> None:
    lines.next()
    lines.next()
    casings = []
    for _ in range(lines.count()):
        lines.next()
        ends = []
        for _ in range(2):
            lines.next()
            ends.append(lines.numbers()[:3])
        lines.next()
        lines.next()
        # Place and length. All of them begin at the surface.
        casings.append([*ends[0][:2], abs(ends[1][2] - ends[0][2])])
    out.casings = np.array(casings)
    out.log.append(
        f"{len(casings)} electrode(s) are metal casings. They are "
        "calculated as perfect conductors."
    )


def _read_electrodes(lines: _Lines, out: _File) -> None:
    lines.next()
    if lines.says("number"):
        lines.next()
    count = lines.count()
    compressed = False
    while lines.says("subsurface", "compressed", "borehole", "layer"):
        text = lines.next().lower()
        out.buried |= text.startswith("subsurface")
        compressed |= text.startswith("compressed")
    points = np.zeros((count, 4))
    for i in range(count):
        if compressed:
            row = lines.numbers()[1:]
        else:
            lines.next()
            lines.next()
            row = lines.numbers()
        if len(row) < 2:
            raise ValueError("a point electrode needs x and y")
        points[i, : min(len(row), 4)] = row[:4]
    if out.points is not None:
        points = np.vstack([out.points, points])
    out.points = points


def _read_rows(
    lines: _Lines, out: _File, number: int, array: int, user: bool
) -> None:
    """Read the measurements, and their headers."""
    count = lines.count()
    dates: list[str] = []
    polarization = None
    error = False
    while True:
        if lines.says("time lapse", "time-lapse"):
            dates = _read_dates(lines)
        elif lines.says("ip present"):
            lines.next()
            name = lines.next().lower()
            unit = lines.next().lower()
            polarization = name, unit, lines.numbers()
        elif lines.says("error"):
            for _ in range(3):
                lines.next()
            error = True
        else:
            break
    times = max(len(dates), 1)
    counted = number == _GENERAL or number in _BOREHOLES
    vector = array == _VECTOR
    size = 3 if out.buried else 2
    ip = 0
    if polarization is not None:
        windows = polarization[2]
        ip = int(windows[0]) if len(windows) > 3 else 1
    single = ip == 1
    after = times * (1 + ip + error) + user
    place = np.full((2 * count if vector else count, 4, 3), np.nan)
    values = np.empty((count, 2 * (1 + single) if vector else after))
    for i in range(count):
        row = lines.numbers()
        poles = int(row[0]) if counted else _POLES.get(array, 4)
        if counted:
            row = row[1:]
        if poles not in _ORDER:
            raise SurveyError(
                f"Measurement {i} has {poles} electrodes. Expected 2 "
                "to 4."
            )
        part = size * (poles + vector)
        while len(row) < part + values.shape[1]:
            row += lines.numbers()
        points = np.array(row[:part]).reshape(-1, size)
        order = ["abmn".index(p) for p in _ORDER[poles]]
        if vector:
            place[2 * i, order, :size] = points[:-1]
            place[2 * i + 1, order[:-1], :size] = points[:-2]
            place[2 * i + 1, order[-1], :size] = points[-1]
        else:
            place[i, order, :size] = points
        values[i] = row[part : part + values.shape[1]]
    if vector:
        values = values.reshape(count, 1 + single, 2)
        values = values.transpose(0, 2, 1).reshape(2 * count, -1)
        out.log.append(
            f"The {count} measurements of the vector array, with "
            "their two voltages, are used as "
            f"{2 * count} measurements with four electrodes."
        )
    out.place = place
    if user:
        out.factor = values[:, -1]
    table = {"value": values[:, 0]}
    out.table = pd.DataFrame(table)
    if polarization is not None:
        name, unit, window = polarization
        at = times
        if len(window) > 3:
            window = _join_windows(values, at, window, out.log)
        out.table["resistivity"] = values[:, 0]
        _add_polarization(
            out.table, values[:, at], name, unit, window, out.log
        )
        out.table = out.table.drop(columns="resistivity")
    if error:
        with np.errstate(divide="ignore", invalid="ignore"):
            part = np.abs(
                values[:, times * (1 + max(ip, 0))] / values[:, 0]
            )
        out.table["error"] = np.where(part > 0, part, 1e-6)
    for i, date in enumerate(dates):
        out.dates[date] = values[:, i]


def _read_dates(lines: _Lines) -> list[str]:
    """Read the names of the dates of a time-lapse file."""
    lines.next()
    lines.next()
    if lines.count():
        raise SurveyError(
            "This file has a ground that changes during a "
            "measurement, which Res3dinv does not use either."
        )
    lines.next()
    count = lines.count()
    lines.next()
    unit = lines.next()
    times = [0.0]
    for _ in range(count - 1):
        lines.next()
        times.append(lines.numbers()[0])
    if len(set(times)) < count:
        return [f"date {i}" for i in range(1, count + 1)]
    return [f"{time:g} {unit}" for time in times]


def _read_end(lines: _Lines, out: _File) -> None:
    """Read what comes after the measurements."""
    while lines.at < len(lines.lines):
        if lines.says("topography"):
            lines.next()
            _read_hills(lines, out)
        elif lines.says("fixed"):
            lines.next()
            for _ in range(lines.count()):
                out.zones.append(_read_region(lines))
        elif lines.says("underwater"):
            _read_water(lines, out)
        elif lines.says("sharp"):
            _read_limits(lines, out)
        elif lines.says("global"):
            _read_turn(lines, out)
        else:
            # Zeros, or the comments of another program.
            lines.next()


def _read_hills(lines: _Lines, out: _File) -> None:
    along = lines.count() == 2
    if lines.says("topography in"):
        lines.next()
        lines.next()
        count = lines.count()
        lines.next()
        out.hills = lines.points(count, 4)[:, 1:]
        if along:
            out.log.append(
                "The file says that the distances follow the slope. "
                "They were used as distances on the map. Give the "
                "true places if the slopes are steep."
            )
        return
    x, y = out.lines
    z = _read_many(lines, len(x) * len(y)).reshape(len(y), len(x))
    u, v = np.meshgrid(x, y)
    if along and np.ptp(z):
        u = _flatten(x, z.T).T
        v = _flatten(y, z)
        for values, axis in ((u, 1), (v, 0)):
            if not np.isfinite(values).all():
                raise SurveyError(
                    "The topography is steeper than the distances "
                    "between the electrodes along the ground allow, "
                    f"in the direction {'yx'[axis]}."
                )
        read = [
            RegularGridInterpolator(
                (y, x), w, bounds_error=False, fill_value=None
            )
            for w in (u, v)
        ]
        seen = np.isfinite(out.place[..., 0])
        points = out.place[seen][:, 1::-1]
        moved = np.column_stack([f(points) for f in read])
        out.place[seen, :2] = moved
        out.log.append(
            "The distances of the file follow the slope. They were "
            "changed to distances on the map, up to "
            f"{np.abs(moved - points[:, ::-1]).max():.2g} m."
        )
    out.hills = np.column_stack([u.ravel(), v.ravel(), z.ravel()])


def _flatten(x: NDArray, z: NDArray) -> NDArray:
    """Return horizontal distances, from distances along a slope."""
    step = np.diff(x)[:, None] ** 2 - np.diff(z, axis=0) ** 2
    with np.errstate(invalid="ignore"):
        step = np.sqrt(step)
    start = np.full((1, z.shape[1]), x[0])
    return np.cumsum(np.vstack([start, step]), axis=0)


def _read_region(lines: _Lines) -> KnownVolume:
    shape = lines.next()[:1].upper()
    if shape != "R":
        raise ValueError(f"unknown shape {shape!r} of a region")
    corners = np.sort(lines.points(2, 3), axis=0)
    values = lines.numbers()
    weight = max(lines.numbers()[0], 1.0)
    return KnownVolume(
        values[0],
        easting=tuple(corners[:, 0]),
        northing=tuple(corners[:, 1]),
        depth=tuple(corners[:, 2]),
        # A large weight makes the region change less.
        error=_FREE / weight,
        polarization=values[1]
        if len(values) > 1 and values[1] > 0
        else None,
    )


def _read_water(lines: _Lines, out: _File) -> None:
    lines.next()
    lines.next()
    rho = lines.numbers()[0]
    if lines.says("rectangular"):
        for _ in range(3):
            lines.next()
    lines.next()
    level = lines.numbers()[0]
    if lines.says("type"):
        lines.next()
        out.surface_factor = lines.count() == 1
    out.water = Water(rho, level)


def _read_limits(lines: _Lines, out: _File) -> None:
    lines.next()
    lines.next()
    for _ in range(lines.count()):
        # "Boundary 1 parameters", "Boundary type", its type, "Group
        # weight", and a weight that only Res3dinv uses.
        for _ in range(5):
            lines.next()
        rho = None
        if lines.says("fixed"):
            lines.next()
            known = lines.count() == 1
            if known:
                lines.next()
                rho = lines.numbers()[0]
        lines.next()
        count = lines.count()
        lines.next()
        points = lines.points(count, 3)
        out.borders.append(points)
        if rho is not None:
            out.zones.append(
                KnownVolume(
                    rho, depth=(None, points), error=_WATER, sharp=True
                )
            )


def _read_turn(lines: _Lines, out: _File) -> None:
    """Read three points with their places on the map."""
    lines.next()
    lines.next()
    lines.next()
    lines.next()
    count = lines.count()
    lines.next()
    pairs = lines.points(count, 4)
    here = np.column_stack([pairs[:, :2], np.ones(count)])
    if np.linalg.matrix_rank(here) < 3:
        out.log.append(
            "The global coordinates were not used: three points that "
            "are not on one line are needed."
        )
        return
    found = np.linalg.lstsq(here, pairs[:, 2:], rcond=None)[0]
    turn = found[:2].T
    size = np.linalg.svd(turn, compute_uv=False)
    if np.abs(size - 1).max() > _STRETCH:
        out.log.append(
            "The global coordinates were not used: they do not have "
            "the distances of the site."
        )
        return
    out.turn = turn, found[2]
    out.log.append(
        "The places are those of the global coordinates of the file."
    )


def _make(file: _File) -> tuple[SiteSurvey, dict[str, NDArray]]:
    """Return the survey, with resistances."""
    electrodes, rows = _find_electrodes(file)
    table = file.table.drop(columns="value")
    probe = _Factor(file, electrodes)
    factor = (
        np.ones(len(rows)) if file.resistance else probe.factor(rows)
    )
    values = {
        date: value / factor for date, value in file.dates.items()
    }
    with np.errstate(invalid="ignore"):
        table["resistance"] = file.table["value"].to_numpy() / factor
    good = np.isfinite(table["resistance"]).to_numpy()
    good = good & (file.table["value"].to_numpy() != 0)
    if not good.all():
        file.log.append(
            f"{(~good).sum()} measurement(s) without a value were "
            "left out."
        )
    table[list(POLES)] = rows
    table = table[good].reset_index(drop=True)
    known = _move(file, electrodes)
    if file.casings is not None:
        electrodes["casing"] = _put_casings(file, electrodes)
    if file.hills is None and np.ptp(electrodes["elevation"]) == 0:
        hills = None
    else:
        hills = file.hills
    survey = SiteSurvey(
        _name_lines(electrodes, table),
        table,
        None
        if hills is None
        else pd.DataFrame(
            hills, columns=["easting", "northing", "elevation"]
        ),
    )
    survey.known |= known
    survey.log = file.log
    if file.tank is not None:
        file.tank.check(survey)
    return survey, {d: v[good] for d, v in values.items()}


def _find_electrodes(file: _File) -> tuple[pd.DataFrame, NDArray]:
    """Return each electrode once, and those of the measurements."""
    place = file.place
    count = len(place)
    for name, point in file.remote.items():
        i = "abmn".index(name)
        free = np.isnan(place[:, i, 0])
        place[free, i, :2] = point[:2]
        place[free, i, 2] = 0.0
    seen = np.isfinite(place[..., 0])
    found = place[seen]
    found[:, 2] = np.nan_to_num(found[:, 2])
    usual = _find_spacing(found)
    points, which = np.unique(
        (found / (_SAME * usual)).round().astype(np.int64),
        axis=0,
        return_inverse=True,
    )
    first = np.unique(which.ravel(), return_index=True)[1]
    points = found[first]
    rows = np.full((count, 4), FAR)
    rows[seen] = which.ravel()
    elevation = np.full(len(points), np.nan)
    if file.points is not None:
        # The list of the electrodes gives their elevation.
        listed = file.points[:, [0, 1, 3]]
        gap, near = cKDTree(listed).query(points)
        own = gap < _SAME * usual * 2
        elevation[own] = file.points[near[own], 2]
    for point in file.remote.values():
        if len(point) > 2:
            own = np.hypot(*(points[:, :2] - point[:2]).T) < 1e-6
            elevation[own] = point[2]
    unknown = np.isnan(elevation)
    if unknown.any():
        elevation[unknown] = 0.0
        if file.hills is not None:
            from ..survey._surface import make_surface

            surface = make_surface(file.hills)
            elevation[unknown] = surface(points[unknown, :2])
    return (
        pd.DataFrame(
            {
                "easting": points[:, 0],
                "northing": points[:, 1],
                "elevation": elevation,
                "depth": np.maximum(points[:, 2], 0),
            }
        ),
        rows,
    )


def _find_spacing(points: NDArray) -> float:
    some = np.unique(points.round(6), axis=0)
    if len(some) < 2:
        raise ValueError("a site needs more electrodes")
    return float(np.median(cKDTree(some).query(some, k=2)[0][:, 1]))


class _Factor:
    """The geometric factor that a file used."""

    def __init__(self, file: _File, electrodes: pd.DataFrame) -> None:
        self.file = file
        place = electrodes[["easting", "northing"]].to_numpy()
        height = electrodes["elevation"].to_numpy()
        self.under = electrodes["depth"].to_numpy()
        self.place = np.column_stack([place, 0 * height])
        if file.linear:
            self.place[:, 2] = height
        if file.water is not None and not file.surface_factor:
            # The surface is that of the water.
            deep = np.maximum(file.water.level - height, 0)
            self.under = self.under + deep

    def factor(self, rows: NDArray) -> NDArray:
        """Return it for each measurement."""
        file = self.file
        if file.factor is not None:
            return file.factor
        total = np.zeros(len(rows))
        for one, two, sign in (
            (0, 2, 1),
            (0, 3, -1),
            (1, 2, -1),
            (1, 3, 1),
        ):
            near = (rows[:, one] >= 0) & (rows[:, two] >= 0)
            if not file.exact:
                # The file took these two as infinitely far.
                for pole in (one, two):
                    if "abmn"[pole] in file.remote:
                        near[:] = False
            i, j = rows[near, one], rows[near, two]
            flat = self.place[i] - self.place[j]
            deep = self.under[i] - self.under[j]
            gap = np.sqrt((flat**2).sum(axis=1) + deep**2)
            image = np.sqrt(gap**2 + 4 * self.under[i] * self.under[j])
            total[near] += sign * (1 / gap + 1 / image) / 2
        with np.errstate(divide="ignore"):
            return 2 * np.pi / total


def _put_casings(file: _File, electrodes: pd.DataFrame) -> NDArray:
    """Return the length of the casing of each electrode."""
    out = np.zeros(len(electrodes))
    points = file.casings[:, :2]
    if file.turn is not None:
        points = points @ file.turn[0].T + file.turn[1]
    place = electrodes[["easting", "northing"]].to_numpy()
    top = electrodes["depth"].to_numpy() == 0
    gap, near = cKDTree(place[top]).query(points)
    size = _find_spacing(place)
    for i, away, length in zip(
        near, gap, file.casings[:, 2], strict=True
    ):
        if away < 0.1 * size:
            out[np.flatnonzero(top)[i]] = length
    return out


def _move(file: _File, electrodes: pd.DataFrame) -> dict[str, Any]:
    """Put all on the map, and return what is known of the ground."""
    zones, borders = file.zones, file.borders
    if file.turn is not None:
        turn, shift = file.turn
        names = ["easting", "northing"]
        electrodes[names] = electrodes[names] @ turn.T + shift
        if file.hills is not None:
            file.hills[:, :2] = file.hills[:, :2] @ turn.T + shift
        moved = []
        for zone in zones:
            corners = None
            if zone.easting is not None:
                x, y = np.meshgrid(zone.easting, zone.northing)
                corners = np.column_stack([x.ravel(), y.ravel()])
                corners = corners[[0, 1, 3, 2]] @ turn.T + shift
            top, bottom = (
                np.column_stack([d[:, :2] @ turn.T + shift, d[:, 2]])
                if isinstance(d, np.ndarray)
                else d
                for d in zone.depth
            )
            moved.append(
                KnownVolume(
                    zone.resistivity,
                    corners=corners,
                    depth=(top, bottom),
                    error=zone.error,
                    sharp=zone.sharp,
                    polarization=zone.polarization,
                )
            )
        zones = moved
        borders = [
            np.column_stack([b[:, :2] @ turn.T + shift, b[:, 2]])
            for b in borders
        ]
        if file.tank is not None:
            raise SurveyError(
                "A tank can not have global coordinates."
            )
    known: dict[str, Any] = {}
    if zones:
        known["zones"] = zones
        file.log.append(
            f"The file gives {len(zones)} region(s) with a known "
            "resistivity. ERT3D uses them."
        )
    if borders:
        known["borders"] = borders
        file.log.append(
            f"The file gives {len(borders)} known limit(s) between "
            "layers. ERT3D uses them."
        )
    if file.water is not None:
        level = file.water.level
        wet = electrodes["elevation"] < level
        if wet.any():
            known["water"] = file.water
            file.log.append(
                f"{wet.sum()} electrodes are under water of "
                f"{file.water.resistivity:g} ohm.m."
            )
        else:
            file.log.append(
                "All the electrodes are above the water, at "
                f"{level:g} m: it was not used."
            )
    if file.tank is not None:
        known["tank"] = file.tank
    return known


def _name_lines(
    electrodes: pd.DataFrame, table: pd.DataFrame
) -> pd.DataFrame:
    """Name the lines, if each one was measured alone."""
    rows = table[list(POLES)].to_numpy()
    if electrodes["depth"].any():
        return electrodes
    for name, other in (("northing", "x"), ("easting", "y")):
        side = electrodes[name].to_numpy().round(3)
        lines = np.unique(side)
        if not 2 <= len(lines) <= len(side) / 4:
            continue
        own = np.append(side, np.nan)[rows]
        if (
            np.nanmax(
                np.ptp(
                    np.where(
                        np.isnan(own),
                        np.nanmean(own, axis=1)[:, None],
                        own,
                    ),
                    axis=1,
                )
            )
            < 1e-6
        ):
            symbol = "y" if other == "x" else "x"
            along = "easting" if other == "x" else "northing"
            out = electrodes.assign(
                line=[f"{symbol} = {v:g}" for v in side]
            )
            order = np.lexsort([out[along], side])
            new = np.empty(len(order), dtype=int)
            new[order] = np.arange(len(order))
            table[list(POLES)] = np.append(new, FAR)[rows]
            return out.iloc[order].reset_index(drop=True)
    return electrodes


def write_res3dinv(survey: SiteSurvey, path: Path) -> None:
    """Write a survey, with the arbitrary electrodes of Res3dinv."""
    table, data = survey.electrodes, survey.data
    near = ~survey.remote
    unit = survey.spacing
    grid = []
    for name in ("easting", "northing"):
        values = table[name].to_numpy()[near]
        low, high = values.min(), values.max()
        count = max(int(np.ceil((high - low) / unit - 0.01)), 1) + 1
        grid.append(low + unit * np.arange(count))
    out = [
        "Written by watex",
        f"{len(grid[0])},{len(grid[1])}",
        "Nonuniform grid",
        "x-location of grid-lines",
        " ".join(f"{v:.10g}" for v in grid[0]),
        "y-location of grid-lines",
        " ".join(f"{v:.10g}" for v in grid[1]),
        str(_GENERAL),
        "0",
        "Type of measurements (Resistivity=0,Resistance=1)",
        "1",
    ]
    tank = survey.tank
    if tank is not None:
        out += [
            "Tank Model",
            "Boundary positions",
            "x boundary positions (-x,+x)",
            "{:.10g},{:.10g}".format(*tank.easting),
            "y boundary positions (-y,+y)",
            "{:.10g},{:.10g}".format(*tank.northing),
            "z boundary position",
            f"{tank.depth:.10g}",
        ]
    place = table[["easting", "northing", "elevation", "depth"]]
    place = place.to_numpy(float)
    casing = survey.casing
    pipes = np.flatnonzero(casing)
    if len(pipes):
        out += [
            "Long Electrodes Present",
            "Number of long electrodes",
            str(len(pipes)),
        ]
        for i, k in enumerate(pipes, 1):
            x, y, _, top = place[k]
            out += [
                f"Long Electrode {i}",
                "Top Location",
                f"{x:.10g},{y:.10g},{top:.10g}",
                "Bottom Location",
                f"{x:.10g},{y:.10g},{top + casing[k]:.10g}",
                "Resistivity and cross-sectional area",
                "0.0001,0.05",
            ]
    out += [
        "Point Electrodes outside grid present",
        "Number of point electrodes",
        str(len(place)),
        "Subsurface point electrodes present",
        "Compressed format used for point electrodes coordinates",
    ]
    out += [
        f"{i} {x:.10g},{y:.10g},{z:.10g},{d:.10g}"
        for i, (x, y, z, d) in enumerate(place, 1)
    ]
    out.append(str(len(data)))
    more = []
    if "chargeability" in data:
        out += ["IP present", "Chargeability", "mV/V", "0.1,1.0"]
        more.append(data["chargeability"])
    elif "phase" in data:
        out += ["IP present", "Phase angle", "mrad", "0.0,1.0"]
        more.append(-data["phase"])
    if "error" in data:
        out += [
            "Error estimate for data present",
            "Type of error estimate (0=same unit as data)",
            "0",
        ]
        more.append(data["error"] * data["resistance"].abs())
    values = np.column_stack([data["resistance"], *more])
    order = {2: (0, 2), 3: (0, 2, 3), 4: (0, 1, 2, 3)}
    for row, some in zip(
        data[list(POLES)].to_numpy(), values, strict=True
    ):
        if row[1] >= 0 and row[3] < 0:
            # B alone is near: it is the same as M and N exchanged.
            row = row[[2, 3, 0, 1]]
        used = [p for p in row if p >= 0]
        row = [row[k] for k in order[len(used)]]
        text = "  ".join(
            "{:.10g} {:.10g} {:.10g}".format(*place[k, [0, 1, 3]])
            for k in row
        )
        some = " ".join(f"{v:.8g}" for v in some)
        out.append(f"{len(row)} {text}  {some}")
    hills = survey.topography.to_numpy()
    if np.ptp(hills[:, 2]) or survey.water is not None:
        out += [
            "Topography",
            "1",
            "Topography in unstructured list",
            "Number of points in list",
            str(len(hills)),
            "List of topography data points (index,x,y,z)",
        ]
        out += [
            f"{i} {x:.10g} {y:.10g} {z:.10g}"
            for i, (x, y, z) in enumerate(hills, 1)
        ]
    out += _write_known(survey, place)
    out += ["0"] * 5
    # Res3dinv is a program of Windows.
    text = "\n".join(out) + "\n"
    path.write_text(text, encoding="utf-8", newline="\r\n")


def _write_known(survey: SiteSurvey, place: NDArray) -> list[str]:
    """Return the regions, the water and the limits."""
    out, regions = [], []
    low, high = place[:, :2].min(axis=0), place[:, :2].max(axis=0)
    lost = 0
    for zone in survey.known.get("zones", ()):
        flat = not any(isinstance(d, np.ndarray) for d in zone.depth)
        if zone.corners is not None or not flat:
            lost += 1
            continue
        east = zone.easting or (low[0], high[0])
        north = zone.northing or (low[1], high[1])
        top, bottom = zone.depth
        bottom = min(bottom, 10 * float(np.max(high - low)))
        rho = f"{zone.resistivity:.8g}"
        if zone.polarization is not None:
            rho += f",{zone.polarization:.8g}"
        regions += [
            "R",
            f"{east[0]:.10g},{north[0]:.10g},{top:.10g}",
            f"{east[1]:.10g},{north[1]:.10g},{bottom:.10g}",
            rho,
            f"{max(_FREE / zone.error, 1.0):.4g}",
        ]
    if lost:
        raise SurveyError(
            f"{lost} known zone(s) are not a box, and these files can "
            "not hold them. Take them out of `survey.known`."
        )
    if regions:
        out += ["FIXED REGIONS", str(len(regions) // 5), *regions]
    water = survey.water
    if water is not None:
        out += [
            "Underwater survey parameters",
            "Resistivity of water layer",
            f"{water.resistivity:.8g}",
            "Rectangular limits of water layer",
            "{:.10g},{:.10g}".format(*low),
            "{:.10g},{:.10g}".format(*high),
            "Elevation of water surface",
            f"{water.level:.10g}",
            "Type of geometric factor (1=surface,0=exact)",
            "0",
        ]
    borders = [
        b for b in survey.known.get("borders", ()) if b.shape[1] == 3
    ]
    if borders:
        out += ["Sharp layers present", "Number of boundaries"]
        out.append(str(len(borders)))
        for i, border in enumerate(borders, 1):
            out += [
                f"Boundary {i} parameters",
                "Boundary type",
                "Layer",
                "Group weight",
                "1.0",
                "Number of points on boundary",
                str(len(border)),
                "x and y and z coordinates of points",
            ]
            out += [
                "{:.10g},{:.10g},{:.10g}".format(*p) for p in border
            ]
    return out
