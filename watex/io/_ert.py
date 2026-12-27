from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import NDArray, SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..survey import ElectricalSurvey
from ..survey._names import leave_far
from ..survey._operation import find_operation
from ..utils.validation import find_columns
from ._table import read_table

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
}
_WITHOUT_N = (1, 2, 4, 5)
_OPTIONAL = [
    "b",
    "n",
    "resistance",
    "resistivity",
    "phase",
    "chargeability",
    "error",
    "phase_error",
]


@with_docs(SHARED_DOCS)
def read_ert(
    data: SurveyLike,
    *,
    topography: SurveyLike | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> ElectricalSurvey:
    """Read a section measured with many electrodes.

    Parameters
    ----------
    data : str, path-like or DataFrame
        A Res2dinv file (``.dat``), a file of a WDA resistivity meter
        (``.WDA``, Wenner array), or a table with the positions of
        the electrodes ``a``, ``b``, ``m`` and ``n`` (m), and
        ``resistance`` or ``resistivity``. Files with a phase or a
        chargeability are read too, and those of a Syscal
        (``.bin``), and those of pyGIMLi and BERT (``.data`` or
        ``.ohm``).
    topography : str, path-like or DataFrame, optional
        A table with ``x`` and ``elevation`` (m), or the points of a
        GPS as :func:`read_waypoints` reads them. By default, the
        one of the Res2dinv file, if there is one.
    %(columns)s
    %(sheet)s

    Returns
    -------
    ElectricalSurvey
        What WATex decided is listed in ``survey.log``.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> field = pd.DataFrame(
    ...     {"A": [0, 5], "M": [10, 15], "N": [15, 20], "R": [1.1, 1]}
    ... )
    >>> wx.read_ert(field, columns={"R": "resistance"})
    ElectricalSurvey(2 measurements, 5 electrodes from 0 to 20 m)
    """
    ground, slope, frequency, log = None, False, None, []
    kind = (
        Path(data).suffix.lower()
        if isinstance(data, (str, Path))
        else ""
    )
    if kind == ".dat":
        table, ground, slope, frequency = _read_res2dinv(
            Path(data), log
        )
    elif kind in (".data", ".ohm"):
        table, ground = _read_unified(Path(data))
    elif kind == ".wda":
        table = _read_wda(Path(data))
    else:
        frame, log = read_table(data, sheet=sheet, wanted="line")
        found, renamed = find_columns(
            frame, ["a", "m"], _OPTIONAL, columns=columns
        )
        log += renamed
        table = frame[list(found.values())]
        table = table.set_axis(list(found), axis=1)
        extra = find_operation(frame)
        table[list(extra)] = extra
        if not {"resistance", "resistivity"} & set(table):
            raise SurveyError(
                "The table has no resistance or resistivity. Name it "
                "with columns={'your column': 'resistance'}."
            )
    if topography is not None:
        ground, slope = read_ground(topography), False
    table = _same_sign(leave_far(table, log), log)
    if slope:
        # Without the hill, the file has the distances of the tape.
        survey = ElectricalSurvey(table).with_topography(
            ground, along_ground=True
        )
        log.append(
            "The distances of this file follow the slope. They were "
            "changed into horizontal ones."
        )
    else:
        survey = ElectricalSurvey(table, ground)
    survey.log[:0] = log
    survey.frequency = frequency
    return survey


def _same_sign(table: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """Exchange M and N where the expected voltage is negative."""
    if "resistance" not in table or "n" not in table:
        return table
    poles = table.columns.intersection([*"abmn"])
    probe = ElectricalSurvey(table[poles])
    turned = probe.geometric_factor < 0
    if not turned.any():
        return table
    table = table.copy()
    table.loc[turned, ["m", "n"]] = table.loc[
        turned, ["n", "m"]
    ].to_numpy()
    # Many instruments write the size of the voltage without its sign.
    signed = (table["resistance"] < 0).any()
    if signed:
        table.loc[turned, "resistance"] *= -1
    log.append(
        f"M and N were exchanged in {turned.sum()} measurement(s), so "
        "that the expected voltage is positive."
        + (
            ""
            if signed
            else " The file gives resistances without sign."
        )
    )
    return table


# Layout of a WDA file, found by comparison with its Res2dinv export.
_WDA_HEADER, _WDA_ROW = 524, 148


def read_ground(topography: SurveyLike) -> pd.DataFrame:
    """Read ``x`` and ``elevation`` of points of the ground."""
    frame, _ = read_table(topography)
    found, _ = find_columns(frame, ["x", "elevation"], [])
    ground = frame[list(found.values())]
    return ground.set_axis(list(found), axis=1)


#: Columns of a file of pyGIMLi or BERT, and their names in WATex.
_UNIFIED = {
    **{pole: pole for pole in "abmn"},
    "r": "resistance",
    "rhoa": "resistivity",
    "ip": "phase",
    "err": "error",
}
#: Units written in these files, as a part of the usual one.
_PARTS = {"ma": 1e-3, "mv": 1e-3, "%": 1e-2}


def _read_unified(
    path: Path,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Read the electrodes and the measurements of pyGIMLi and BERT."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [one.strip() for one in text.splitlines() if one.strip()]
    try:
        places, rest = _read_part(lines, ["x", "z"])
        table, _ = _read_part(rest, [*"abmn", "rhoa"])
    except (ValueError, IndexError) as error:
        raise SurveyError(
            f"{path.name!r} is not a file of pyGIMLi or BERT. It "
            "needs the electrodes, then the measurements."
        ) from error
    if {"u", "i"} <= set(table) and not {"r", "rhoa"} & set(table):
        table["r"] = table["u"] / table["i"]
    names = {c: _UNIFIED[c] for c in table if c in _UNIFIED}
    table = table[list(names)].rename(columns=names)
    if not {"resistance", "resistivity"} & set(table):
        raise SurveyError(f"{path.name!r} has no resistance.")
    if "error" in table:
        # The instrument writes 0 for a very small one.
        table["error"] = table["error"].clip(lower=1e-6)
    if not {"a", "m"} <= set(table):
        raise SurveyError(f"{path.name!r} does not name A and M.")
    x = places["x"].to_numpy()
    for pole in table.columns.intersection([*"abmn"]):
        number = table[pole].to_numpy().astype(int)
        if number.max() > len(x):
            raise SurveyError(
                f"{path.name!r} uses the electrode {number.max()}, "
                f"and has only {len(x)}."
            )
        # An electrode with the number 0 is far away.
        table[pole] = np.where(number > 0, x[number - 1], np.nan)
    if "y" in places and np.ptp(places["y"]) > 0 and "z" not in places:
        places["z"] = places["y"]
    ground = None
    if "z" in places and np.ptp(places["z"]) > 0:
        ground = places[["x", "z"]].set_axis(
            ["x", "elevation"], axis=1
        )
    return table, ground


def _read_part(
    lines: list[str], usual: list[str]
) -> tuple[pd.DataFrame, list[str]]:
    """Read a number of rows, the names, and the rows."""
    count = int(lines[0].split("#")[0])
    start, words = 1, []
    if lines[1].startswith("#"):
        start, words = 2, lines[1].lstrip("# ").lower().split()
    # Some instruments write several tabs at the end.
    rows = [
        [float(v) for v in one.split("#")[0].split()]
        for one in lines[start : start + count]
    ]
    width = min((len(row) for row in rows), default=0)
    # The line can also be a sentence: "x z position of each one".
    if width < len(words) or not {"x", "a"} & set(words):
        words = usual
    if len(rows) < count or width < len(words):
        raise ValueError("rows")
    part = {}
    for number, word in enumerate(words):
        # "u/mV" names its unit too.
        name, _, unit = word.partition("/")
        values = [row[number] for row in rows]
        part[name] = np.array(values) * _PARTS.get(unit, 1)
    return pd.DataFrame(part), lines[start + count :]


def _read_wda(path: Path) -> pd.DataFrame:
    """Read the binary file of a WDA resistivity meter."""
    raw = path.read_bytes()
    body = raw[_WDA_HEADER:]
    if not raw.startswith(b"WDA") or len(body) % _WDA_ROW:
        raise SurveyError(f"{path.name!r} is not a WDA file.")
    if not body:
        raise SurveyError(f"{path.name!r} has no measurement.")
    spacing = float(np.frombuffer(raw, "<f4", 1, 132)[0])
    rows = np.frombuffer(body, np.uint8).reshape(-1, _WDA_ROW)
    numbers = rows[:, 60:76].copy().view("<i4")
    voltage, current, _, resistivity = (
        rows[:, 12:28].copy().view("<f4").astype(float).T
    )
    table = pd.DataFrame(
        numbers * spacing - spacing, columns=["a", "m", "n", "b"]
    )
    table["resistivity"] = resistivity
    # An electrode without a number is far away.
    table[["a", "m", "n", "b"]] = table[["a", "m", "n", "b"]].where(
        numbers > 0
    )
    # Only Wenner files of this instrument were seen, so check that
    # the electrodes explain the resistivity.
    try:
        factor = ElectricalSurvey(table).geometric_factor
    except SurveyError:
        factor = np.full(len(table), np.nan)
    expected = np.abs(factor * voltage / current)
    if not np.allclose(expected, np.abs(resistivity), rtol=1e-3):
        raise SurveyError(
            f"The electrodes of {path.name!r} do not agree with its "
            "resistivities. Export it "
            "to the Res2dinv format with the software of the "
            "instrument, and read the .dat file."
        )
    return table


def _read_res2dinv(
    path: Path, log: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame | None, bool, float | None]:
    """Read the format of Res2dinv, with IP, errors and topography."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines()]
    try:
        return _parse(lines, log)
    except (IndexError, ValueError) as error:
        if isinstance(error, SurveyError):
            raise
        raise SurveyError(
            f"{path.name!r} does not follow the Res2dinv format: "
            f"{error}."
        ) from error


def _parse(
    lines: list[str], log: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame | None, bool, float | None]:
    # Title, spacing, then the number of the array.
    kind = int(_numbers(lines[2])[0])
    at = 3
    resistance = False
    if kind == _GENERAL:
        # Sub-array, a line of text, then 0 or 1.
        resistance = int(_numbers(lines[5])[0]) == 1
        at = 6
        if lines[at].lower().startswith("type of geometric"):
            at += 2
    elif kind not in _ARRAYS:
        names = ", ".join(f"{k} ({v[0]})" for k, v in _ARRAYS.items())
        raise SurveyError(
            f"Array number {kind} of Res2dinv is not read yet. WATex "
            f"reads {names} and {_GENERAL} (general)."
        )
    elif lines[at].lower().startswith("type of measurement"):
        resistance = int(_numbers(lines[at + 1])[0]) == 1
        at += 2
    count = int(_numbers(lines[at])[0])
    middle = int(_numbers(lines[at + 1])[0]) == 1
    # 11 is a chargeability in several windows of time.
    polarized = int(_numbers(lines[at + 2])[0]) in (1, 11)
    several = int(_numbers(lines[at + 2])[0]) == 11
    at += 3
    name = unit = ""
    window: list[float] = []
    if polarized:
        name, unit = lines[at].lower(), lines[at + 1].lower()
        window = _numbers(lines[at + 2])
        at += 3
    errors = lines[at].lower().startswith("error estimate")
    if errors:
        # The errors have the unit of the data.
        at += 3
    rows = [_numbers(line) for line in lines[at : at + count]]
    if len(rows) < count or len({len(r) for r in rows if r}) > 2:
        raise SurveyError(
            f"The file announces {count} measurements, but they could "
            "not all be read."
        )
    at += count
    hill = None
    if kind == _GENERAL:
        place, values, hill = _general(rows)
    else:
        place, values = _usual(rows, kind, middle)
    table = pd.DataFrame(place, columns=list("abmn"))
    value = "resistance" if resistance else "resistivity"
    table[value] = values[:, 0]
    at_value = 1
    if errors:
        size = np.abs(values[:, 0])
        table["error"] = np.maximum(values[:, 1], 1e-6 * size) / size
        at_value = 2
    if several:
        window = _join_windows(values, at_value, window, log)
    if polarized:
        _add_polarization(
            table, values[:, at_value], name, unit, window, log
        )
    # For a phase, the second number is the frequency.
    spectral = "phase" in table and len(window) > 1 and window[1] > 0
    ground, slope = _ground(lines[at:])
    if ground is None and hill is not None:
        ground = hill
        log.append(
            "The elevations written beside the electrodes were read."
        )
    return table, ground, slope, window[1] if spectral else None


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
    rows: list[list[float]],
) -> tuple[NDArray, NDArray, pd.DataFrame | None]:
    """Read lines: count, x and z of each electrode, then values."""
    place = np.full((len(rows), 4), np.nan)
    order = {2: (0, 2), 3: (0, 2, 3), 4: (0, 1, 2, 3)}
    values, points = [], []
    for i, row in enumerate(rows):
        n = int(row[0])
        if n not in order:
            raise SurveyError(
                f"Measurement {i} has {n} electrodes. Expected 2 to 4."
            )
        place[i, order[n]] = row[1 : 1 + 2 * n : 2]
        points += zip(
            row[1 : 1 + 2 * n : 2], row[2 : 1 + 2 * n : 2], strict=True
        )
        values.append(row[1 + 2 * n :])
    hill = pd.DataFrame(points, columns=["x", "elevation"])
    hill = hill.drop_duplicates().sort_values("x", ignore_index=True)
    # Two heights at one place are electrodes in a borehole.
    if hill["x"].duplicated().any() or np.ptp(hill["elevation"]) == 0:
        hill = None
    return place, np.array(values, dtype=float), hill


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
    log.append(
        f"The column {name!r} ({unit}) was not read. WATex reads a "
        "phase in mrad and a chargeability in mV/V or ms."
    )


def _ground(lines: list[str]) -> tuple[pd.DataFrame | None, bool]:
    """Read the topography after the measurements, if there is one.

    Tell also if its distances are measured along the slope.
    """
    start = 0
    if lines and lines[0].lower().startswith("topography"):
        start = 1
    if len(lines) < start + 2:
        return None, False
    flag, count = (_numbers(line) for line in lines[start : start + 2])
    if not flag or int(flag[0]) not in (1, 2) or not any(count):
        return None, False
    n = int(count[0])
    points = [
        _numbers(line)[:2] for line in lines[start + 2 : start + 2 + n]
    ]
    ground = pd.DataFrame(points, columns=["x", "elevation"])
    return ground, int(flag[0]) == 2


def _numbers(line: str) -> list[float]:
    return [float(part) for part in re.split(r"[,;\s]+", line) if part]
