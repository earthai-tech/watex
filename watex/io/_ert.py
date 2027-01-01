from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import NDArray, SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..survey import ElectricalSurvey
from ..survey._ground import from_tape, move_known
from ..survey._names import leave_far
from ..survey._operation import find_operation
from ..survey._survey import ASIDE, BEYOND, DEPTHS, find_null
from ..utils.validation import find_columns
from ._objects import Numbered, is_other, read_object
from ._res2dinv import Res2dinvFile, read_res2dinv
from ._table import read_table
from ._ubc import read_ubc

#: These files have one line, or a reader of their own.
_ONE_LINE = {".dat", ".data", ".ohm", ".obs", ".wda"}
# Less than this under the ground (m) is on it.
_TOUCH = 1e-6
_OPTIONAL = [
    "b",
    "n",
    "resistance",
    "resistivity",
    "phase",
    "chargeability",
    "error",
    "phase_error",
    "chargeability_error",
    *BEYOND,
]


@with_docs(SHARED_DOCS)
def read_ert(
    data: SurveyLike,
    *,
    topography: SurveyLike | None = None,
    line: str | float | None = None,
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
        ``resistance`` or ``resistivity``. For electrodes in
        boreholes, ``a_depth``, ``b_depth``, ``m_depth`` and
        ``n_depth`` are their depths under the ground (m). Files with
        a phase or a chargeability are read too, and those of a Syscal
        (``.bin`` or ``.binx``), those of pyGIMLi and BERT
        (``.data`` or ``.ohm``), and those of UBC-GIF, which SimPEG
        reads (``.obs``). A data container of pyGIMLi or the data of
        SimPEG can be given too, as they are in memory.
    topography : str, path-like or DataFrame, optional
        A table with ``x`` and ``elevation`` (m), or the points of a
        GPS as :func:`read_waypoints` reads them. By default, the
        one of the Res2dinv file, if there is one.
    line : str or float, optional
        Line to read when the file of a Syscal holds several ones: the
        ``y`` of its electrodes (m).
    %(columns)s
    %(sheet)s

    Returns
    -------
    ElectricalSurvey
        What WATex decided is listed in ``survey.log``. The regions
        and the limits that a Res2dinv file gives are in
        ``survey.known``, and :class:`~watex.ERT` uses them.

    See Also
    --------
    read_ert_dates : For a Res2dinv file with several dates.
    write_ert : Write a line for another program.
    from_pygimli, from_simpeg : More choices for these objects.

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
    if is_other(data):
        found = read_object(data)
        return line_of(found, topography)
    ground, file, log = None, None, []
    kind = (
        Path(data).suffix.lower()
        if isinstance(data, (str, Path))
        else ""
    )
    if line is not None and kind in _ONE_LINE:
        raise SurveyError(
            "`line` is for the files of a Syscal that hold several "
            "lines."
        )
    if kind == ".dat" and _is_unified(Path(data)):
        kind = ".ohm"
    if kind == ".dat":
        file = read_res2dinv(Path(data))
        if file.dates:
            raise SurveyError(
                f"{Path(data).name!r} has {len(file.dates)} dates. "
                "Give it to TimeLapse().fit, or read them with "
                "read_ert_dates."
            )
        table, ground, log = file.table, file.ground, file.log
    elif kind in (".data", ".ohm"):
        return line_of(read_unified(Path(data)), topography)
    elif kind == ".obs":
        return line_of(read_ubc(Path(data), 2), topography)
    elif kind == ".wda":
        table = _read_wda(Path(data))
    else:
        frame, log = read_table(
            data, sheet=sheet, wanted="line", line=line
        )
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
    tape = ground_tape = False
    if file is not None:
        tape, ground_tape = file.tape, file.ground_tape
    if topography is not None:
        ground, tape = read_ground(topography), False
        ground_tape = False
    return _make(table, ground, tape, ground_tape, file, log)


@with_docs(SHARED_DOCS)
def read_ert_dates(
    data: SurveyLike,
    *,
    topography: SurveyLike | None = None,
) -> dict[str, ElectricalSurvey]:
    """Read a Res2dinv file that has several dates.

    Parameters
    ----------
    data : str or path-like
        A Res2dinv file (``.dat``) with "Time sequence data".
    topography : str, path-like or DataFrame, optional
        As in :func:`read_ert`.

    Returns
    -------
    dict of ElectricalSurvey
        One survey for each date, in the order of the file, such as
        ``"0 Hours"`` and ``"10 Hours"``. Give it to
        :class:`~watex.TimeLapse`. A measurement that is missing at a
        date, 0 in the file, is left out of this date.

    See Also
    --------
    read_ert : For a file with one date.

    Examples
    --------
    >>> import watex as wx
    >>> dates = wx.read_ert_dates("dam.dat")  # doctest: +SKIP
    >>> wx.TimeLapse().fit(dates)  # doctest: +SKIP
    """
    if (
        not isinstance(data, (str, Path))
        or Path(data).suffix.lower() != ".dat"
    ):
        raise SurveyError(
            "Only a Res2dinv file (.dat) has several dates. Give one "
            "file for each date to TimeLapse().fit."
        )
    file = read_res2dinv(Path(data))
    if not file.dates:
        raise SurveyError(
            f"{Path(data).name!r} has one date. Read it with "
            "read_ert, or give one file for each date to TimeLapse."
        )
    tape, ground_tape = file.tape, file.ground_tape
    ground = file.ground
    if topography is not None:
        ground, tape = read_ground(topography), False
        ground_tape = False
    name = (
        "resistance" if "resistance" in file.table else "resistivity"
    )
    out = {}
    for date, values in file.dates.items():
        log = list(file.log)
        there = values != 0
        if not there.all():
            log.append(
                f"{(~there).sum()} measurement(s) are missing at this "
                "date."
            )
        table = file.table.assign(**{name: values})[there]
        out[date] = _make(
            table.reset_index(drop=True),
            ground,
            tape,
            ground_tape,
            file,
            log,
        )
    return out


def _make(
    table: pd.DataFrame,
    ground: pd.DataFrame | None,
    tape: bool,
    ground_tape: bool,
    file: Res2dinvFile | None,
    log: list[str],
) -> ElectricalSurvey:
    """Return the survey, with horizontal distances."""
    buried = [name for name in DEPTHS if name in table]
    aside = [name for name in ASIDE if name in table]
    if (table[buried] > 0).any(axis=None) or (
        table[aside].fillna(0) != 0
    ).any(axis=None):
        table = _leave_null(table, log)
    else:
        table = leave_far(table, log)
    table = _same_sign(table, log)
    known: dict[str, Any] = {} if file is None else file.known
    if ground is not None and ground_tape:
        # Without the hill, the file has the distances of the tape.
        survey = ElectricalSurvey(table)
        survey.known = known
        survey = survey.with_topography(ground, along_ground=True)
        log.append(
            "The distances of this file follow the slope. They were "
            "changed into horizontal ones."
        )
    elif ground is not None and tape and np.ptp(ground["elevation"]):
        flat = ElectricalSurvey(table)
        start = float(flat.electrodes["x"].min())
        move = from_tape(ground, start)
        frame = flat.to_frame().drop(columns="resistivity")
        for pole in "abmn":
            frame[pole] = move(frame[pole])
        survey = ElectricalSurvey(frame, ground)
        survey.known = move_known(known, move)
        log.append(
            "In this file, the topography has horizontal distances, "
            "and the electrodes those of a tape on the slope, as "
            "Res2dinv asks. Those of the electrodes were changed into "
            "horizontal ones."
        )
    else:
        survey = ElectricalSurvey(table, ground)
        survey.known = known
    survey.log[:0] = log
    if file is not None and file.under_water and survey.water:
        survey = _from_water(survey)
    if file is not None:
        survey.frequency = file.frequency
        survey.coordinates = file.coordinates
    return survey


def _from_water(survey: ElectricalSurvey) -> ElectricalSurvey:
    """Change resistivities that already count the water."""
    x, height = survey.electrodes[["x", "elevation"]].to_numpy().T
    if (survey.water.depth(x, height) <= 0).any():
        raise SurveyError(
            "Some electrodes of this file are on dry ground, and its "
            "resistivities were calculated for electrodes that are "
            "all under water. Write the resistances in the file, or "
            "the resistivities with the usual geometric factor."
        )
    value = survey.data["resistivity"].to_numpy()
    survey = survey.with_data(
        resistance=value / survey.water.geometric_factor(survey)
    )
    survey.log.append(
        "The resistivities of this file already count the water. They "
        "were changed into those of the usual geometric factor."
    )
    return survey


def _leave_null(table: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """Leave out what can not be measured between boreholes."""
    null = find_null(table)
    if not null.any():
        return table
    if null.all():
        raise SurveyError(
            "No measurement can have a voltage: check the depths."
        )
    log.append(
        f"{null.sum()} measurement(s) were left out: over a uniform "
        "ground, their voltage is 0."
    )
    return table[~null].reset_index(drop=True)


def _same_sign(table: pd.DataFrame, log: list[str]) -> pd.DataFrame:
    """Exchange M and N where the expected voltage is negative."""
    if "resistance" not in table or "n" not in table:
        return table
    poles = table.columns.intersection([*"abmn", *BEYOND])
    probe = ElectricalSurvey(table[poles])
    turned = probe.geometric_factor < 0
    if not turned.any():
        return table
    table = table.copy()
    table.loc[turned, ["m", "n"]] = table.loc[
        turned, ["n", "m"]
    ].to_numpy()
    for kind in ("depth", "aside"):
        one, other = f"m_{kind}", f"n_{kind}"
        if {one, other} & set(table):
            both = table.reindex(columns=[one, other]).fillna(0.0)
            both[turned] = both.loc[turned, [other, one]].to_numpy()
            table[[one, other]] = both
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
    "ip": "ip",
    "err": "error",
    "iperr": "ip_error",
}
#: Units written in these files, as a part of the usual one.
_PARTS = {"ma": 1e-3, "mv": 1e-3, "%": 1e-2}


def _is_unified(path: Path) -> bool:
    """Tell if a file begins with the number of its electrodes."""
    with open(path, encoding="utf-8", errors="replace") as file:
        first, second = file.readline(), file.readline()
    return (
        re.match(r"\s*\d+\s*(#|$)", first) is not None
        and re.match(r"\s*#\s*x\b", second) is not None
    )


def read_unified(path: Path) -> Numbered:
    """Read the electrodes and the measurements of pyGIMLi and BERT."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [one.strip() for one in text.splitlines() if one.strip()]
    try:
        places, rest = _read_part(lines, ["x", "z"])
        about = rest[0]
        table, rest = _read_part(rest, [*"abmn", "rhoa"])
    except (ValueError, IndexError) as error:
        raise SurveyError(
            f"{path.name!r} is not a file of pyGIMLi or BERT. It "
            "needs the electrodes, then the measurements."
        ) from error
    return Numbered(
        places,
        table,
        repr(path.name),
        hills=_read_hills(rest),
        ip="chargeability" if "mv/v" in about.lower() else "phase",
    )


def _read_hills(lines: list[str]) -> pd.DataFrame | None:
    """Read the other points of the ground, at the end of a file."""
    try:
        if not lines or int(lines[0].split("#")[0]) < 1:
            return None
        return _read_part(lines, ["x", "y", "z"])[0]
    except (ValueError, IndexError):
        return None


def rename_values(found: Numbered, log: list[str]) -> pd.DataFrame:
    """Give the names, the units and the signs of WATex."""
    table, name = found.table, found.name
    if {"u", "i"} <= set(table) and not {"r", "rhoa"} & set(table):
        table = table.assign(r=table["u"] / table["i"])
    names = {c: _UNIFIED[c] for c in table if c in _UNIFIED}
    table = table[list(names)].rename(columns=names)
    if "error" in table:
        # The instrument writes 0 for a very small one.
        table["error"] = table["error"].clip(lower=1e-6)
    if not {"a", "m"} <= set(table):
        raise SurveyError(f"{name} does not name A and M.")
    most = int(
        table[table.columns.intersection([*"abmn"])].max().max()
    )
    if most > len(found.places):
        raise SurveyError(
            f"{name} uses the electrode {most}, and has only "
            f"{len(found.places)}."
        )
    if "ip" not in table:
        return table.drop(columns="ip_error", errors="ignore")
    if found.ip == "phase":
        # pyGIMLi counts a polarized ground as positive.
        table["ip"] *= -1
        log.append(
            "The polarization was read as a phase in mrad, and its "
            "sign was changed: in WATex it is negative for a "
            "polarized ground."
        )
    else:
        log.append(
            "The polarization was read as a chargeability in mV/V."
        )
    return table.rename(
        columns={"ip": found.ip, "ip_error": f"{found.ip}_error"}
    )


def line_of(
    found: Numbered, topography: SurveyLike | None = None
) -> ElectricalSurvey:
    """Return a line whose electrodes have numbers."""
    log = list(found.log)
    table = rename_values(found, log)
    if not found.plan and not {"resistance", "resistivity"} & set(
        table
    ):
        raise SurveyError(f"{found.name} has no resistance.")
    places = found.places.copy()
    if _is_height(places):
        places["z"] = places.pop("y")
    elif _is_site(places):
        raise SurveyError(
            f"{found.name} has electrodes on several lines. Read it "
            "with read_ert3d."
        )
    x = places["x"].to_numpy()
    hills = _ground_of(found.hills)
    buried = _in_boreholes(places) or _is_below(places, hills)
    if topography is None and buried:
        # The file can say where the ground is, at its end.
        topography = hills
    under = _find_depths(places, topography) if buried else None
    for pole in table.columns.intersection([*"abmn"]):
        number = table[pole].to_numpy().astype(int)
        # An electrode with the number 0 is far away.
        table[pole] = np.where(number > 0, x[number - 1], np.nan)
        if under is not None:
            table[f"{pole}_depth"] = np.where(
                number > 0, under[number - 1], np.nan
            )
    ground = None
    if topography is not None:
        ground = read_ground(topography)
    elif under is None:
        ground = _join_hills(places, hills)
    return _make(table, ground, False, False, None, log)


def _join_hills(
    places: pd.DataFrame, hills: pd.DataFrame | None
) -> pd.DataFrame | None:
    """Return the ground of the electrodes and between them."""
    if "z" not in places:
        return None
    ground = places[["x", "z"]].set_axis(["x", "elevation"], axis=1)
    if hills is not None:
        ground = pd.concat([ground, hills], ignore_index=True)
    if np.ptp(ground["elevation"]) == 0:
        return None
    # The place of an electrode comes before that of another point.
    return ground[~ground["x"].round(6).duplicated()]


def _ground_of(hills: pd.DataFrame | None) -> pd.DataFrame | None:
    """Return the other points of the ground of a line."""
    if hills is None:
        return None
    # In some files, the elevation of a line is in y.
    name = "z" if "z" in hills and np.ptp(hills["z"]) else "y"
    if name not in hills:
        return None
    return hills[["x", name]].set_axis(["x", "elevation"], axis=1)


def _is_below(
    places: pd.DataFrame, hills: pd.DataFrame | None
) -> bool:
    """Tell if the file says that the ground is over an electrode."""
    if hills is None or "z" not in places:
        return False
    both = places.merge(hills, on="x")
    return bool((both["elevation"] - both["z"] > _TOUCH).any())


def _in_boreholes(places: pd.DataFrame) -> bool:
    """Tell if a line has several elevations at one distance."""
    return "z" in places and (
        places["x"].round(3).nunique() < len(places)
    )


def _is_site(places: pd.DataFrame) -> bool:
    """Tell if the electrodes are on a grid or on several lines."""
    if "y" not in places or np.ptp(places["y"]) == 0:
        return False
    return places["x"].round(3).nunique() < len(places) and (
        places[["x", "y"]].round(3).drop_duplicates().shape[0]
        > places["x"].round(3).nunique()
    )


def _is_height(places: pd.DataFrame) -> bool:
    """Tell if the second column is the elevation of a line.

    BERT writes a line as x, y and z, with its elevation in y and only
    zeros in z.
    """
    if "y" not in places or np.ptp(places["y"]) == 0:
        return False
    if "z" not in places:
        return True
    once = places["x"].round(3).nunique() == len(places)
    return once and np.ptp(places["z"]) == 0


def _find_depths(
    places: pd.DataFrame, topography: SurveyLike | None
) -> NDArray | None:
    """Return the depths of electrodes that are in boreholes.

    These files give the elevation of each electrode, and do not say
    where the ground is. Several elevations at one distance are a
    borehole. The ground is then at 0, or the topography says it.
    """
    if "y" in places and np.ptp(places["y"]) > 0:
        return None
    ground = 0.0
    if topography is not None:
        hill = read_ground(topography).sort_values("x")
        ground = np.interp(places["x"], hill["x"], hill["elevation"])
    under = (ground - places["z"]).to_numpy()
    if (under < -1e-6).any():
        raise SurveyError(
            "The electrodes of this file are in boreholes, and some "
            "are higher than the ground. Give its elevation with "
            "`topography`."
        )
    return np.maximum(under, 0.0)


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
    if width < len(words) or not {"x", "a", "s"} & set(words):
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
