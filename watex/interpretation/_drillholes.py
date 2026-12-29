"""Boreholes with assays: where each sample is, and its grade."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..api.typing import NDArray, PathLike
from ..compat.sklearn import POSITIVE, StrOptions, validate_params
from ..exceptions import SurveyError, ValidationError
from ..utils.validation import find_columns, normalize_name

_NAMES = {
    "hole": (
        *("holeid", "bhid", "borehole", "drillhole", "dhid", "id"),
        *("name", "site", "sondage", "forage", "trou", "well"),
    ),
    "from": (
        *("top", "start", "de", "depthfrom", "fromm", "fromdepth"),
        *("depthtop", "topdepth"),
    ),
    "to": (
        *("bottom", "base", "end", "a", "à", "depthto", "tom"),
        *("todepth", "depthbottom", "bottomdepth"),
    ),
    "density": ("sg", "specificgravity", "densite", "densité"),
    "length": (
        *("depth", "totaldepth", "td", "eoh", "maxdepth"),
        "profondeur",
    ),
    "azimuth": ("azi", "az", "bearing", "azimut"),
    "dip": ("inclination", "plunge", "pendage", "inclinaison"),
    "depth": ("at", "surveydepth", "profondeur"),
}
# Two samples that overlap by less than this are only rounded (m).
_ROUNDED = 0.011


class Drillholes:
    """Boreholes with the grade of their samples.

    You get one from :func:`~watex.make_drillholes`.

    Attributes
    ----------
    collars : DataFrame
        One row for each ``hole``: ``easting``, ``northing``,
        ``elevation`` (m, NaN if not known), ``azimuth`` and ``dip``
        at the top (degrees), and ``length`` (m).
    samples : DataFrame
        One row for each sample: ``hole``, ``from`` and ``to`` (m,
        along the borehole), ``grade``, ``density`` if it was given,
        and the middle of the sample: ``easting``, ``northing`` and
        ``down``, its vertical depth under the collar (m).
    grade : str
        Name of the column of the grade, such as ``"Cu"``.
    log : list of str
        What WATex decided, and what to check.
    """

    def __init__(
        self,
        collars: pd.DataFrame,
        samples: pd.DataFrame,
        grade: str,
        log: list[str],
    ) -> None:
        self.collars, self.samples = collars, samples
        self.grade = grade
        self.log = list(log)

    def __repr__(self) -> str:
        long = (self.samples["to"] - self.samples["from"]).sum()
        return (
            f"Drillholes({len(self.collars)} boreholes, "
            f"{len(self.samples)} samples of {self.grade}, "
            f"{long:.0f} m)"
        )

    @validate_params({"length": POSITIVE})
    def composite(self, length: float) -> Drillholes:
        """Join the samples into pieces of the same length.

        Samples of 0.5 m and of 3 m do not have the same weight. Equal
        pieces do, and their grade is the mean of the metres in them.

        Parameters
        ----------
        length : float
            Length of the pieces (m). A piece with samples on less
            than half of it is left out.

        Returns
        -------
        Drillholes
            New boreholes. These ones do not change.
        """
        parts = [
            _composite(rows, length)
            for _, rows in self.samples.groupby("hole", sort=False)
        ]
        samples = pd.concat(parts, ignore_index=True)
        if samples.empty:
            raise ValidationError(
                f"No piece of {length:g} m is sampled on half of its "
                "length. Use a shorter length."
            )
        return Drillholes(self.collars, samples, self.grade, self.log)

    def intervals(
        self, cutoff: float, max_gap: float = 3.0
    ) -> pd.DataFrame:
        """Return the parts of the boreholes over a cut-off grade.

        Parameters
        ----------
        cutoff : float
            Lowest grade of a sample.
        max_gap : float, default=3.0
            Poor ground that can stay inside an interval (m). Its
            grade counts in the mean.

        Returns
        -------
        DataFrame
            ``hole``, ``from``, ``to``, ``metres`` along the borehole,
            and the mean ``grade``. The true thickness is smaller when
            the borehole does not cross the body at a right angle.
        """
        out = []
        for hole, rows in self.samples.groupby("hole", sort=False):
            first = last = None
            for row in rows[rows["grade"] >= cutoff].itertuples():
                start, end = row[2], row[3]
                if first is not None and start - last <= max_gap:
                    last = end
                    continue
                if first is not None:
                    out.append(_mean(hole, rows, first, last))
                first, last = start, end
            if first is not None:
                out.append(_mean(hole, rows, first, last))
        names = ["hole", "from", "to", "metres", "grade"]
        return pd.DataFrame(out, columns=names)


def _mean(
    hole: Any, rows: pd.DataFrame, first: float, last: float
) -> tuple[Any, ...]:
    some = rows[(rows["from"] >= first) & (rows["to"] <= last)]
    long = some["to"] - some["from"]
    grade = float(np.average(some["grade"], weights=long))
    return hole, first, last, last - first, grade


@validate_params(
    {
        "grade": [str],
        "missing": [StrOptions(["skip", "zero"])],
        "columns": [dict, None],
    }
)
def make_drillholes(
    collars: pd.DataFrame | PathLike,
    assays: pd.DataFrame | PathLike,
    *,
    grade: str,
    directions: pd.DataFrame | PathLike | None = None,
    missing: str = "skip",
    columns: Mapping[str, str] | None = None,
) -> Drillholes:
    """Join the collars, the directions and the assays of boreholes.

    WATex places each sample in the ground, and stops on the errors
    that change a tonnage without a sign: samples that overlap, a
    borehole without its collar, or an end over its start.

    Parameters
    ----------
    collars : DataFrame or path
        One row for each ``hole``: ``easting`` and ``northing`` (m).
        ``elevation`` (m), ``length`` (m), ``azimuth`` (degrees from
        the north) and ``dip`` (degrees under the horizontal, 90 is
        vertical) are optional. A CSV file is accepted.
    assays : DataFrame or path
        One row for each sample: ``hole``, ``from``, ``to`` (m, along
        the borehole) and the grade. ``density`` (t/m3) is optional.
    grade : str
        The column of ``assays`` with the grade, such as ``"Cu"``. A
        value under the limit of the laboratory, written ``<0.01`` or
        ``-0.01``, becomes half of this limit.
    directions : DataFrame or path, optional
        Directions measured down the boreholes: ``hole``, ``depth``
        (m), ``azimuth`` and ``dip``. They replace those of
        ``collars``.
    missing : {"skip", "zero"}, default="skip"
        What to do with the samples without a grade: leave them out,
        or count them as waste. Use ``"zero"`` when the core was not
        sent to the laboratory because it had no ore.
    columns : dict, optional
        Your names of the columns: ``{"BH": "hole"}``.

    Returns
    -------
    Drillholes
        The boreholes, ready for :class:`~watex.OreEstimate`.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> collars = pd.DataFrame(
    ...     {
    ...         "hole": ["D1"],
    ...         "easting": [100.0],
    ...         "northing": [50.0],
    ...         "azimuth": [90.0],
    ...         "dip": [60.0],
    ...     }
    ... )
    >>> assays = pd.DataFrame(
    ...     {
    ...         "hole": "D1",
    ...         "from": [0, 2, 4, 6],
    ...         "to": [2, 4, 6, 8],
    ...         "Cu": ["<0.02", 0.4, 0.8, 0.1],
    ...     }
    ... )
    >>> holes = wx.make_drillholes(collars, assays, grade="Cu")
    >>> holes
    Drillholes(1 boreholes, 4 samples of Cu, 8 m)
    >>> holes.samples[["grade", "easting", "down"]].round(2)
       grade  easting  down
    0   0.01    100.5  0.87
    1   0.40    101.5  2.60
    2   0.80    102.5  4.33
    3   0.10    103.5  6.06
    >>> holes.intervals(0.3)
      hole  from   to  metres  grade
    0   D1   2.0  6.0     4.0    0.6
    """
    log: list[str] = []
    top = _find(
        _open(collars, "collars"),
        "collars",
        ["hole", "easting", "northing"],
        ["elevation", "length", "azimuth", "dip"],
        columns,
    )
    table = _open(assays, "assays")
    if grade not in table.columns:
        raise SurveyError(
            f"`assays` has no column {grade!r}. Columns are: "
            f"{', '.join(map(str, table.columns))}."
        )
    samples = _find(
        table, "assays", ["hole", "from", "to"], ["density"], columns
    )
    samples["grade"] = _read_grades(table[grade], log)
    _check_collars(top)
    samples = _check_samples(top, samples, missing, log)
    paths = _read_directions(top, directions, columns, log)
    samples = samples.sort_values(["hole", "from"], kind="stable")
    middle = (samples["from"] + samples["to"]).to_numpy() / 2
    place = np.empty((len(samples), 3))
    for hole, rows in samples.groupby("hole").indices.items():
        place[rows] = _follow(*paths[hole], middle[rows])
    start = top.set_index("hole").loc[samples["hole"]]
    samples["easting"] = start["easting"].to_numpy() + place[:, 0]
    samples["northing"] = start["northing"].to_numpy() + place[:, 1]
    samples["down"] = place[:, 2]
    top["azimuth"] = [paths[h][1][0] for h in top["hole"]]
    top["dip"] = [paths[h][2][0] for h in top["hole"]]
    deepest = samples.groupby("hole")["to"].max()
    top["length"] = top["length"].fillna(top["hole"].map(deepest))
    return Drillholes(
        top.reset_index(drop=True),
        samples.reset_index(drop=True),
        grade,
        log,
    )


def _open(table: Any, name: str) -> pd.DataFrame:
    if isinstance(table, (str, Path)):
        table = pd.read_csv(table)
    if not isinstance(table, pd.DataFrame):
        raise ValidationError(
            f"`{name}` needs a table or a CSV file. Got "
            f"{type(table).__name__}."
        )
    if table.empty:
        raise SurveyError(f"`{name}` is empty.")
    return table


def match_names(
    table: pd.DataFrame,
    wanted: list[str],
    columns: Mapping[str, str] | None,
) -> dict[Any, str]:
    """Return the name of WATex for each column that has one."""
    given = {
        yours: ours
        for yours, ours in (columns or {}).items()
        if yours in table.columns and ours in wanted
    }
    names = dict(given)
    plain = {normalize_name(c): c for c in table.columns}
    for one in wanted:
        if one in names.values():
            continue
        for other in (one, *_NAMES.get(one, ())):
            yours = plain.get(other)
            if yours is not None and yours not in names:
                names[yours] = one
                break
    if "easting" in wanted:
        # The usual spellings of coordinates are known elsewhere.
        for ours in ("easting", "northing", "elevation"):
            if ours in wanted and ours not in names.values():
                found, _ = find_columns(table, [], [ours])
                names |= {yours: o for o, yours in found.items()}
    return names


def _find(
    table: pd.DataFrame,
    name: str,
    needed: list[str],
    optional: list[str],
    columns: Mapping[str, str] | None,
) -> pd.DataFrame:
    """Return the columns with the names of WATex, as numbers."""
    names = match_names(table, [*needed, *optional], columns)
    lost = [one for one in needed if one not in names.values()]
    if lost:
        raise SurveyError(
            f"`{name}` needs a column {lost[0]!r}. Columns are: "
            f"{', '.join(map(str, table.columns))}."
        )
    out = pd.DataFrame({o: table[y] for y, o in names.items()})
    if out["hole"].isna().any():
        raise SurveyError(f"`{name}` has a row without a borehole.")
    out["hole"] = out["hole"].astype(str).str.strip()
    for one in out.columns.drop("hole"):
        try:
            out[one] = pd.to_numeric(out[one]).astype(float)
        except (TypeError, ValueError) as error:
            raise SurveyError(
                f"The column {one!r} of `{name}` is not a number "
                f"everywhere: {error}."
            ) from None
    for one in needed[1:]:
        if out[one].isna().any():
            hole = out.loc[out[one].isna(), "hole"].iloc[0]
            raise SurveyError(
                f"`{name}` has no {one!r} for the borehole {hole!r}."
            )
    return out.reindex(
        columns=[
            *needed,
            *(o for o in optional if o in out or name == "collars"),
        ]
    )


def _read_grades(values: pd.Series, log: list[str]) -> NDArray:
    text = values.astype(str).str.strip().str.replace(",", ".")
    under = text.str.startswith("<")
    grades = pd.to_numeric(text.str.lstrip("< "), errors="coerce")
    empty = values.isna() | text.isin(["", "nan", "None", "-"])
    wrong = grades.isna() & ~empty
    if wrong.any():
        raise SurveyError(
            f"The grade {values[wrong].iloc[0]!r} is not a number. "
            "Leave it empty, or write <0.01 for a value under the "
            "limit of the laboratory."
        )
    under |= grades < 0
    if under.any():
        log.append(
            f"{int(under.sum())} grades under the limit of the "
            "laboratory were replaced by half of this limit."
        )
    out = grades.to_numpy(float, copy=True)
    out[under] = np.abs(out[under]) / 2
    return out


def _check_collars(top: pd.DataFrame) -> None:
    twice = top["hole"].duplicated()
    if twice.any():
        raise SurveyError(
            f"The borehole {top.loc[twice, 'hole'].iloc[0]!r} has "
            "two collars."
        )


def _check_samples(
    top: pd.DataFrame,
    samples: pd.DataFrame,
    missing: str,
    log: list[str],
) -> pd.DataFrame:
    lost = sorted(set(samples["hole"]) - set(top["hole"]))
    if lost:
        raise SurveyError(
            f"The borehole {lost[0]!r} of `assays` has no collar."
        )
    without = sorted(set(top["hole"]) - set(samples["hole"]))
    if without:
        log.append(
            f"{len(without)} boreholes have no assay and are not "
            f"used: {', '.join(without[:5])}. If they met no ore, "
            "add them with a grade of 0: they matter as much."
        )
    turned = ~(samples["to"] > samples["from"]) | (samples["from"] < 0)
    if turned.any():
        row = samples[turned].iloc[0]
        raise SurveyError(
            f"In the borehole {row['hole']!r}, a sample goes from "
            f"{row['from']:g} to {row['to']:g} m."
        )
    samples = samples.sort_values(["hole", "from"], kind="stable")
    same = samples["hole"].eq(samples["hole"].shift())
    over = same & (samples["from"] < samples["to"].shift() - _ROUNDED)
    if over.any():
        row = samples[over].iloc[0]
        raise SurveyError(
            f"In the borehole {row['hole']!r}, two samples overlap at "
            f"{row['from']:g} m. The same metal would count twice."
        )
    length = samples["hole"].map(top.set_index("hole")["length"])
    if (samples["to"] > length + 0.5).any():
        hole = samples.loc[samples["to"] > length + 0.5, "hole"]
        log.append(
            f"The borehole {hole.iloc[0]!r} has samples below its "
            "length. Check it."
        )
    empty = samples["grade"].isna()
    if empty.any():
        if missing == "zero":
            samples.loc[empty, "grade"] = 0.0
            what = "counted as waste"
        else:
            samples = samples[~empty]
            what = (
                "left out. If the core was not sent because it had no "
                "ore, use missing='zero', or the grade is too high"
            )
        log.append(
            f"{int(empty.sum())} samples without grade: {what}."
        )
    if samples.empty:
        raise SurveyError("No sample has a grade.")
    return samples


def _read_directions(
    top: pd.DataFrame,
    directions: pd.DataFrame | PathLike | None,
    columns: Mapping[str, str] | None,
    log: list[str],
) -> dict[str, tuple[NDArray, NDArray, NDArray]]:
    """Return depths, azimuths and dips for each borehole."""
    given = {}
    if directions is not None:
        table = _find(
            _open(directions, "directions"),
            "directions",
            ["hole", "depth", "azimuth", "dip"],
            [],
            columns,
        ).sort_values("depth")
        given = dict(list(table.groupby("hole")))
    out, straight = {}, []
    for row in top.itertuples():
        if row.hole in given:
            rows = given[row.hole]
            depth, turn, dip = (
                rows[n].to_numpy(float)
                for n in ("depth", "azimuth", "dip")
            )
        else:
            dip = np.array([row.dip])
            turn = np.array([row.azimuth])
            if np.isnan(dip[0]):
                straight.append(row.hole)
                dip, turn = np.array([90.0]), np.array([0.0])
            elif np.isnan(turn[0]):
                if abs(dip[0]) < 89.5:
                    raise SurveyError(
                        f"The borehole {row.hole!r} is inclined and "
                        "has no azimuth."
                    )
                turn = np.array([0.0])
            depth = np.array([0.0])
        if (np.abs(dip) > 90).any():
            raise SurveyError(
                f"The borehole {row.hole!r} has a dip of "
                f"{dip[np.abs(dip) > 90][0]:g} degrees."
            )
        if (dip < 0).any() and (dip > 0).any():
            raise SurveyError(
                f"The borehole {row.hole!r} has dips with both signs."
            )
        out[row.hole] = depth, turn, np.abs(dip)
    if straight:
        log.append(
            f"{len(straight)} boreholes have no dip and are taken as "
            f"vertical: {', '.join(straight[:5])}."
        )
    return out


def _follow(
    depth: NDArray, azimuth: NDArray, dip: NDArray, wanted: NDArray
) -> NDArray:
    """Return east, north and down along a borehole that bends."""
    turn, fall = np.radians(azimuth), np.radians(dip)
    way = np.stack(
        [
            np.cos(fall) * np.sin(turn),
            np.cos(fall) * np.cos(turn),
            np.sin(fall),
        ],
        axis=1,
    )
    if depth[0] > 0:
        depth, way = np.r_[0, depth], np.vstack([way[:1], way])
    end = max(float(wanted.max()), depth[-1]) + 1
    depth, way = np.r_[depth, end], np.vstack([way, way[-1:]])
    # Minimum curvature: an arc of a circle between two directions.
    bend = np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1, 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        round_ = np.where(bend > 1e-6, 2 / bend * np.tan(bend / 2), 1)
    step = np.diff(depth) / 2 * round_
    move = step[:, None] * (way[1:] + way[:-1])
    path = np.vstack([np.zeros(3), np.cumsum(move, axis=0)])
    # Close points on each arc, then straight between them.
    fine = [path[:1]]
    at = [depth[:1]]
    for i, angle in enumerate(bend):
        part = np.linspace(0, 1, 9 if angle > 1e-6 else 2)[1:]
        if angle > 1e-6:
            half = np.tan(part * angle / 2) / angle
            turned = (
                np.sin((1 - part) * angle)[:, None] * way[i]
                + np.sin(part * angle)[:, None] * way[i + 1]
            ) / np.sin(angle)
            long = depth[i + 1] - depth[i]
            fine.append(
                path[i] + long * half[:, None] * (way[i] + turned)
            )
        else:
            fine.append(path[i] + part[:, None] * move[i])
        at.append(depth[i] + part * (depth[i + 1] - depth[i]))
    fine, at = np.vstack(fine), np.concatenate(at)
    return np.column_stack(
        [np.interp(wanted, at, fine[:, j]) for j in range(3)]
    )


def _composite(rows: pd.DataFrame, length: float) -> pd.DataFrame:
    start, end = rows["from"].to_numpy(), rows["to"].to_numpy()
    first = np.floor(start.min() / length)
    edges = np.arange(first, np.ceil(end.max() / length) + 1) * length
    part = np.minimum(end, edges[1:, None]) - np.maximum(
        start, edges[:-1, None]
    )
    part = np.maximum(part, 0)
    long = part.sum(axis=1)
    keep = long >= length / 2
    part, long = part[keep], long[keep]
    out = pd.DataFrame(
        {
            "hole": rows["hole"].iloc[0],
            "from": edges[:-1][keep],
            "to": edges[1:][keep],
        }
    )
    for name in ("grade", "easting", "northing", "down"):
        out[name] = part @ rows[name].to_numpy() / long
    if "density" in rows:
        known = rows["density"].notna().to_numpy()
        some = part[:, known].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["density"] = (
                part[:, known] @ rows["density"].to_numpy()[known]
            ) / some
    return out
