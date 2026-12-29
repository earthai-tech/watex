from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.typing import NDArray, PathLike, SurveyLike
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..survey import SiteSurvey
from ..survey._operation import find_operation
from ..survey._surface import make_surface, read_points
from ..survey._survey import _VALUES, FAR, POLES
from ..utils.validation import find_columns
from ._ert import _UNIFIED, _is_unified, _read_part
from ._res3dinv import is_res3dinv, read_res3dinv, write_res3dinv
from ._table import read_table

__all__ = ["read_ert3d", "read_ert3d_dates", "write_ert3d"]

_PLACES = ("easting", "northing", "elevation", "depth", "casing")
# Two electrodes at one place on the map, within this part of the
# spacing, are in a borehole.
_SAME = 0.01


@with_docs(SHARED_DOCS)
def read_ert3d(
    data: SurveyLike,
    *,
    topography: SurveyLike | None = None,
    columns: Mapping[str, str] | None = None,
    sheet: str | int | None = None,
) -> SiteSurvey:
    """Read a site measured with electrodes in all directions.

    Parameters
    ----------
    data : str, path-like or DataFrame
        A Res3dinv file (``.dat``), a file of pyGIMLi or BERT with
        ``x``, ``y`` and ``z``, or a table. A table has the places
        ``a_easting``, ``a_northing``, and the same for ``b``, ``m``
        and ``n`` (m), and ``resistance`` or ``resistivity``. Without
        ``b`` or ``n``, or where they are empty, this electrode is
        infinitely far. Optional: ``a_elevation`` of the ground,
        ``a_depth`` under it for a borehole, ``a_casing`` for the
        length of a metal casing (m), and ``chargeability``,
        ``phase`` or ``error``.
    topography : str, path-like or DataFrame, optional
        A table with ``easting``, ``northing`` and ``elevation`` of
        points of the ground (m). By default, that of the file.
    %(columns)s
    %(sheet)s

    Returns
    -------
    SiteSurvey
        What WATex decided is listed in ``survey.log``. The known
        regions, the limits, the water and the tank that a Res3dinv
        file gives are in ``survey.known``, and
        :class:`~watex.ERT3D` uses them.

    See Also
    --------
    read_ert3d_dates : For several dates.
    write_ert3d : Write a file for Res3dinv.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> table = pd.DataFrame(
    ...     {
    ...         "a_easting": [0, 5],
    ...         "a_northing": [0, 0],
    ...         "m_easting": [0, 5],
    ...         "m_northing": [5, 5],
    ...         "resistance": [3.2, 3.0],
    ...     }
    ... )
    >>> wx.read_ert3d(table)
    SiteSurvey(2 measurements, 4 electrodes, 5 x 5 m)
    """
    survey, dates = _read(data, columns, sheet, topography)
    if dates:
        raise SurveyError(
            f"{Path(str(data)).name!r} has {len(dates)} dates. Give "
            "it to TimeLapse3D().fit, or read them with "
            "read_ert3d_dates."
        )
    return survey


@with_docs(SHARED_DOCS)
def read_ert3d_dates(
    data: PathLike
    | Mapping[str, SurveyLike | SiteSurvey]
    | Sequence[SurveyLike | SiteSurvey],
    *,
    topography: SurveyLike | None = None,
    columns: Mapping[str, str] | None = None,
) -> dict[str, SiteSurvey]:
    """Read a site that was measured at several dates.

    Parameters
    ----------
    data : str, path-like, mapping or sequence
        One Res3dinv file with several dates. Or one file for each
        date, in the order of time: the keys of a mapping are the
        dates, and without them the names of the files are used.
    topography : str, path-like or DataFrame, optional
        As in :func:`read_ert3d`.
    %(columns)s

    Returns
    -------
    dict of SiteSurvey
        For :class:`~watex.TimeLapse3D`. A measurement that is missing
        at a date is left out there.
    """
    if isinstance(data, (str, Path)):
        survey, dates = _read(data, columns, None, topography)
        if not dates:
            raise SurveyError(
                f"{Path(data).name!r} has one date only. Read it with "
                "read_ert3d, or give several files."
            )
        out = {}
        for date, values in dates.items():
            good = np.isfinite(values) & (values != 0)
            out[date] = survey.with_data(
                resistance=np.where(good, values, 1.0)
            ).select(good)
        return out
    if not isinstance(data, Mapping):
        try:
            files = list(data)
        except TypeError:
            raise ValidationError(
                "Give the dates as a list, or as a dict with their "
                "names."
            ) from None
        data = {
            Path(one).stem
            if isinstance(one, (str, Path))
            else f"survey {i}": one
            for i, one in enumerate(files, 1)
        }
        if len(data) < len(files):
            raise ValidationError(
                "Two files have the same name. Give a dict with the "
                "dates."
            )
    return {
        str(name): one
        if isinstance(one, SiteSurvey)
        else read_ert3d(one, topography=topography, columns=columns)
        for name, one in data.items()
    }


def write_ert3d(survey: SiteSurvey, path: PathLike) -> Path:
    """Write a site for Res3dinv, or as a table.

    Parameters
    ----------
    survey : SiteSurvey
        The measurements, with their electrodes, the topography and
        what is known of the ground.
    path : str or path-like
        ``.dat`` for a Res3dinv file, or ``.csv`` for a table that
        :func:`read_ert3d` reads.

    Returns
    -------
    Path
        The file.
    """
    if not isinstance(survey, SiteSurvey):
        raise ValidationError(
            "`survey` must be a SiteSurvey, got "
            f"{type(survey).__name__}."
        )
    path = Path(path)
    kind = path.suffix.lower()
    if kind == ".csv":
        survey.to_frame().to_csv(path, index=False)
    elif kind == ".dat":
        if "resistance" not in survey.data:
            raise SurveyError(
                "This site has no measurements to write."
            )
        write_res3dinv(survey, path)
    else:
        raise ValidationError(
            f"{path.name!r}: use a name that ends with .dat or .csv."
        )
    return path


def _read(
    data: SurveyLike,
    columns: Mapping[str, str] | None,
    sheet: str | int | None,
    topography: SurveyLike | None,
) -> tuple[SiteSurvey, dict[str, NDArray]]:
    """Return the survey, and its dates if the file has some."""
    ground = None
    if topography is not None:
        table, _ = read_table(topography)
        ground = read_points(table, "elevation", "topography")
        ground = pd.DataFrame(
            ground, columns=["easting", "northing", "elevation"]
        )
    if isinstance(data, (str, Path)):
        path = Path(data)
        kind = path.suffix.lower()
        text = kind in (".dat", ".data", ".ohm", ".shm", ".txt")
        if text and _is_unified(path):
            return _read_unified(path, ground), {}
        if kind == ".dat":
            if not is_res3dinv(path):
                raise SurveyError(
                    f"{path.name!r} is not a file of Res3dinv. If it "
                    "is one line for Res2dinv, use read_ert."
                )
            survey, dates = read_res3dinv(path)
            if ground is not None:
                survey = survey.with_topography(ground)
            return survey, dates
    frame, log = read_table(data, sheet=sheet)
    survey = _read_columns(frame, columns, ground)
    survey.log = log + survey.log
    return survey, {}


def _read_columns(
    frame: pd.DataFrame,
    columns: Mapping[str, str] | None,
    ground: pd.DataFrame | None,
) -> SiteSurvey:
    """Read a table with the places of the electrodes."""
    wanted = [f"{p}_{n}" for p in "am" for n in _PLACES[:2]]
    more = [
        f"{p}_{n}"
        for p in POLES
        for n in _PLACES
        if f"{p}_{n}" not in wanted
    ]
    found, log = find_columns(
        frame, wanted, [*more, *_VALUES], columns=columns
    )
    table = frame[list(found.values())].set_axis(list(found), axis=1)
    count = len(table)
    place = np.full((count, 4, len(_PLACES)), np.nan)
    for i, pole in enumerate(POLES):
        for j, name in enumerate(_PLACES):
            if f"{pole}_{name}" in table:
                place[:, i, j] = pd.to_numeric(
                    table[f"{pole}_{name}"], errors="coerce"
                )
    near = np.isfinite(place[..., :2]).all(axis=2)
    if not near[:, [0, 2]].all():
        row = int(np.flatnonzero(~near[:, [0, 2]].all(axis=1))[0])
        raise SurveyError(
            f"Measurement {row} has no place for A or for M."
        )
    points = place[near]
    points[:, 3:] = np.nan_to_num(points[:, 3:])
    high = np.isfinite(points[:, 2]).all()
    if not high:
        points[:, 2] = 0.0
    _, first, which = np.unique(
        points[:, [0, 1, 3]].round(4),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    rows = np.full((count, 4), FAR)
    rows[near] = which.ravel()
    electrodes = pd.DataFrame(points[first], columns=[*_PLACES])
    if not high or ground is not None:
        electrodes = electrodes.drop(columns="elevation")
    values = table[[n for n in _VALUES if n in table]]
    data = pd.concat(
        [
            pd.DataFrame(rows, columns=list(POLES)),
            values.reset_index(drop=True),
            find_operation(frame).reset_index(drop=True),
        ],
        axis=1,
    )
    if not {"resistance", "resistivity"} & set(data):
        raise SurveyError(
            "The table has no resistance or resistivity. Name it "
            "with columns={'your column': 'resistance'}."
        )
    out = SiteSurvey(electrodes, data, ground)
    out.log = list(log)
    return out


def _read_unified(
    path: Path, ground: pd.DataFrame | None
) -> SiteSurvey:
    """Read the electrodes and the measurements of pyGIMLi and BERT."""
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = [one.strip() for one in text.splitlines() if one.strip()]
    try:
        places, rest = _read_part(lines, ["x", "y", "z"])
        table, rest = _read_part(rest, [*"abmn", "rhoa"])
    except (ValueError, IndexError) as error:
        raise SurveyError(
            f"{path.name!r} is not a file of pyGIMLi or BERT. It "
            "needs the electrodes, then the measurements."
        ) from error
    if "y" not in places:
        raise SurveyError(
            f"{path.name!r} has one line only. Read it with read_ert."
        )
    if {"u", "i"} <= set(table) and not {"r", "rhoa"} & set(table):
        table["r"] = table["u"] / table["i"]
    names = {c: _UNIFIED[c] for c in table if c in _UNIFIED}
    table = table[list(names)].rename(columns=names)
    rows = table.reindex(columns=list(POLES), fill_value=0)
    if rows.to_numpy().max() > len(places):
        raise SurveyError(
            f"{path.name!r} uses an electrode that it does not have."
        )
    table[list(POLES)] = rows.astype(int) - 1
    if "error" in table:
        # The instrument writes 0 for a very small one.
        table["error"] = table["error"].clip(lower=1e-6)
    z = places["z"].to_numpy() if "z" in places else np.zeros(1)
    electrodes = pd.DataFrame(
        {
            "easting": places["x"],
            "northing": places["y"],
            "elevation": np.broadcast_to(z, len(places)),
        }
    )
    log: list[str] = []
    electrodes = _find_holes(electrodes, ground, log)
    extra = _read_hills(rest)
    if ground is None and extra is not None:
        ground = extra
    if not {"resistance", "resistivity"} & set(table):
        log.append(f"{path.name} has no value, only the electrodes.")
    out = SiteSurvey(electrodes, table, ground)
    out.log = log
    return out


def _read_hills(lines: list[str]) -> pd.DataFrame | None:
    """Read the other points of the ground, at the end of a file."""
    if not lines:
        return None
    try:
        count = int(lines[0].split("#")[0])
        if count < 1:
            return None
        points, _ = _read_part(lines, ["x", "y", "z"])
        points = points[["x", "y", "z"]]
    except (ValueError, IndexError, KeyError):
        return None
    return points.set_axis(
        ["easting", "northing", "elevation"], axis=1
    )


def _find_holes(
    table: pd.DataFrame, ground: pd.DataFrame | None, log: list[str]
) -> pd.DataFrame:
    """Return the depths of electrodes that are in boreholes.

    These files give the elevation of each electrode, and do not say
    where the ground is. Several elevations at one place are a
    borehole. The ground is then that of the other electrodes, or 0.
    """
    points = table.to_numpy(float)
    unit = max(np.ptp(points, axis=0)) * _SAME / 10
    where = (points[:, :2] / max(unit, 1e-9)).round()
    _, hole, count = np.unique(
        where, axis=0, return_inverse=True, return_counts=True
    )
    deep = count[hole.ravel()] > 1
    if not deep.any():
        return table
    if ground is not None:
        top = make_surface(
            read_points(ground, "elevation", "topography")
        )(points[:, :2])
    elif (~deep).any():
        top = make_surface(points[~deep])(points[:, :2])
        # The first electrode of a hole can be on the ground.
        top = np.maximum(
            top,
            np.maximum.reduceat(
                points[np.argsort(hole.ravel(), kind="stable"), 2],
                np.append(0, np.cumsum(count)[:-1]),
            )[hole.ravel()],
        )
    else:
        top = np.zeros(len(points))
    under = top - points[:, 2]
    if (under < -1e-6).any():
        raise SurveyError(
            "The electrodes of this file are in boreholes, and some "
            "are higher than the ground. Give its elevation with "
            "`topography`."
        )
    under[~deep] = 0.0
    log.append(
        f"{(under > 0).sum()} electrodes are in "
        f"{(count > 1).sum()} boreholes."
    )
    return table.assign(
        elevation=np.where(deep, top, points[:, 2]),
        depth=np.maximum(under, 0.0),
    )
