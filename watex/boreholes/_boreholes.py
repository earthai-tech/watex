"""One object for the boreholes of a site, for water and for ore."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..api.typing import ArrayLike, NDArray, PathLike
from ..compat.sklearn import (
    NOT_NEGATIVE,
    NUMBER,
    POSITIVE,
    YES_NO,
    StrOptions,
    closest,
    validate_params,
)
from ..exceptions import SurveyError, ValidationError
from ..interpretation import Drillholes, make_drillholes
from ..interpretation._drillholes import _follow, _read_directions
from ..utils.validation import check_option
from ._check import OVER, find_problems
from ._core import find_intervals, measure_core
from ._coring import describe_runs, find_sound, judge_core, put_on_runs
from ._plot import LogStyle, Trace, draw_along, draw_log
from ._read import (
    COLLAR,
    Problem,
    check_names,
    read_collars,
    read_directions,
    read_table,
)
from ._rocks import HATCHES, Paint, paint_words
from ._sheet import draw_sheet
from ._tables import find_first, join_tables, put_on_line, summarize
from ._well import compare_screens

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..hydrogeology import PumpingTest

# Columns that describe_core makes.
_DESCRIBED = (
    *("length", "recovery", "solid", "rqd", "rqd_class"),
    *("fractures_per_m", "strength", "strength_class"),
)


class Boreholes:
    """Boreholes of a site, with all their tables.

    A borehole for water and a borehole for ore are described in the
    same way: a place, a direction, and tables with depths. WATex
    reads the tables, says what is wrong in them, and gives them to
    its other methods.

    Parameters
    ----------
    tables : dict of DataFrame or path, or DataFrame
        Your tables, with the names that you choose: ``{"rocks": ...,
        "assays": ...}``. Each one has a column ``hole``, then
        ``from`` and ``to`` (m) for layers, or ``depth`` (m) for
        readings such as a gamma log. The other columns are yours. A
        CSV file is accepted, and one table alone is called
        ``"layers"``.
    collars : DataFrame or path, optional
        One row for each ``hole``: ``easting``, ``northing`` and
        ``elevation`` (m), ``length`` (m), ``azimuth`` (degrees from
        the north) and ``dip`` (degrees under the horizontal, 90 is
        vertical). Only ``hole`` is needed, and other columns are
        kept. Without collars, the boreholes are vertical and have no
        place.
    directions : DataFrame or path, optional
        Directions measured down the boreholes: ``hole``, ``depth``
        (m), ``azimuth`` and ``dip``. They replace those of
        ``collars``.
    columns : dict, optional
        Your names of the columns, for all the tables: ``{"Sondage":
        "hole", "Lito": "rock"}``. Usual names such as ``BHID`` or
        ``XCOLLAR`` are found without it.

    Attributes
    ----------
    collars : DataFrame
        One row for each borehole. An unknown length is the deepest
        depth of the tables.
    tables : dict of DataFrame
        The tables, with the depths in order.
    directions : DataFrame or None
        The directions that were measured.
    log : list of str
        What WATex decided when it read the tables.

    See Also
    --------
    OreEstimate : Tonnes and grade from boreholes and sections.
    PumpingTest : What a borehole says about its aquifer.

    Notes
    -----
    Depths are along the borehole, as drillers measure them. The
    results that need vertical depths say it.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> rocks = pd.DataFrame(
    ...     {
    ...         "hole": ["F1", "F1", "F2", "F2"],
    ...         "from": [0, 12, 0, 20],
    ...         "to": [12, 60, 20, 80],
    ...         "rock": ["laterite", "granite", "laterite", "granite"],
    ...     }
    ... )
    >>> collars = pd.DataFrame(
    ...     {
    ...         "hole": ["F1", "F2"],
    ...         "easting": [100.0, 180.0],
    ...         "northing": [50.0, 60.0],
    ...     }
    ... )
    >>> holes = wx.Boreholes({"rocks": rocks}, collars)
    >>> holes
    Boreholes(2 boreholes, 140 m, tables: rocks)
    >>> holes.check()
    Empty DataFrame
    Columns: [hole, table, depth, level, problem]
    Index: []
    >>> holes.find_top("granite")
      hole  easting  northing   top  bottom
    0   F1    100.0      50.0  12.0    60.0
    1   F2    180.0      60.0  20.0    80.0
    """

    @validate_params({"columns": [dict, None]})
    def __init__(
        self,
        tables: Mapping[str, Any] | pd.DataFrame | PathLike,
        collars: pd.DataFrame | PathLike | None = None,
        directions: pd.DataFrame | PathLike | None = None,
        *,
        columns: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(tables, Mapping):
            tables = {"layers": tables}
        for name in tables:
            if not isinstance(name, str) or name in _KEPT:
                raise ValidationError(
                    f"A table can not be called {name!r}. Choose a "
                    "name such as 'rocks'."
                )
        columns = dict(columns or {})
        problems: list[Problem] = []
        self.log: list[str] = []
        self.tables = {
            name: read_table(table, name, columns, problems, self.log)
            for name, table in tables.items()
        }
        given = collars is not None
        if given:
            top = read_collars(collars, columns, problems, self.log)
        elif self.tables:
            names = pd.concat(
                [t["hole"] for t in self.tables.values()]
            )
            top = pd.DataFrame({"hole": names.unique()})
            top[COLLAR] = np.nan
        else:
            raise ValidationError("Give a table or the collars.")
        self.directions = None
        if directions is not None:
            self.directions = read_directions(
                directions, columns, problems, self.log
            )
        if columns:
            check_names(
                columns,
                _read_again([*tables.values(), collars, directions]),
            )
        self.collars = top
        problems += find_problems(
            top, self.tables, self.directions, given
        )
        self._problems = problems
        self._fill_length()

    def _fill_length(self) -> None:
        ends = [
            t.groupby("hole")["to" if "to" in t else "depth"].max()
            for t in self.tables.values()
        ]
        if not ends:
            return
        deepest = pd.concat(ends).groupby(level=0).max()
        length = self.collars["length"]
        self.collars["length"] = length.fillna(
            self.collars["hole"].map(deepest)
        )

    def __repr__(self) -> str:
        long = self.collars["length"].sum()
        names = ", ".join(self.tables) or "none"
        return (
            f"Boreholes({len(self.collars)} boreholes, {long:.0f} m, "
            f"tables: {names})"
        )

    def __len__(self) -> int:
        return len(self.collars)

    @property
    def names(self) -> list[str]:
        """Names of the boreholes."""
        return list(self.collars["hole"])

    def check(self) -> pd.DataFrame:
        """Return what is wrong or unusual in the tables.

        Returns
        -------
        DataFrame
            One row for each problem: ``hole``, ``table``, ``depth``
            (m), ``level`` and ``problem``. An ``"error"`` stops the
            calculations that use the table. A ``"warning"`` can be
            right, but look at it. A ``"note"`` is only to know, such
            as a part of a borehole without a sample.

        Notes
        -----
        WATex changes nothing by itself. Correct the file and read it
        again, or leave a borehole out with :meth:`select`.
        """
        out = pd.DataFrame(self._problems, columns=Problem._fields)
        order = out["level"].map({"error": 0, "warning": 1, "note": 2})
        order = order.sort_values(kind="stable").index
        return out.loc[order].reset_index(drop=True)

    def _refuse(self, *names: str) -> None:
        """Stop when a table has an error."""
        errors = [
            p
            for p in self._problems
            if p.level == "error" and p.table in names
        ]
        if not errors:
            return
        one = errors[0]
        where = f"table {one.table!r}"
        if one.hole:
            where = f"borehole {one.hole!r}, {where}"
        if np.isfinite(one.depth):
            where += f", {one.depth:g} m"
        raise SurveyError(
            f"The tables have {len(errors)} error(s). The first, "
            f"{where}: {one.problem}. See check() for all of them. "
            "Correct the file, or leave the borehole out with "
            "select()."
        )

    def select(
        self,
        holes: Iterable[str] | None = None,
        *,
        without: Iterable[str] = (),
    ) -> Boreholes:
        """Keep some of the boreholes.

        Parameters
        ----------
        holes : list of str, optional
            The boreholes to keep. By default, all.
        without : list of str, optional
            The boreholes to leave out.

        Returns
        -------
        Boreholes
            New boreholes. These ones do not change.
        """
        without = _list(without)
        kept = self.names if holes is None else _list(holes)
        known = set(self.names)
        for table in (*self.tables.values(), self.directions):
            if table is not None:
                known |= set(table["hole"])
        for hole in (*kept, *without):
            if hole not in known:
                raise ValidationError(
                    f"No borehole is called {hole!r}."
                    f"{closest(hole, sorted(known))}"
                )
        kept = set(kept) - set(without)
        if not kept & set(self.names):
            raise ValidationError("No borehole is left.")
        out = object.__new__(Boreholes)
        out.log = list(self.log)
        out.collars = _keep(self.collars, kept)
        out.tables = {
            n: _keep(t, kept) for n, t in self.tables.items()
        }
        out.directions = None
        if self.directions is not None:
            out.directions = _keep(self.directions, kept)
        out._problems = [p for p in self._problems if p.hole in kept]
        return out

    @validate_params({"column": [str], "names": [dict]})
    def rename(
        self, column: str, names: Mapping[str, str]
    ) -> Boreholes:
        """Give other names to rocks, or to other words of a column.

        Use it to turn the codes of a company into words, or to join
        rocks that are the same for your question.

        Parameters
        ----------
        column : str
            Column with words, such as ``"rock"``.
        names : dict
            ``{"AND": "andesite"}``. The words that you do not give
            stay, and ``log`` lists them.

        Returns
        -------
        Boreholes
            New boreholes. These ones do not change.
        """
        name, column = self._find(column)
        table = self.tables[name]
        self._need_words(name, column)
        words = table[column].dropna().unique()
        for word in names:
            if word not in words:
                raise ValidationError(
                    f"No row of {column!r} is {word!r}."
                    f"{closest(word, list(words))}"
                )
        out = self.select()
        new = table[column].map(names)
        changed = new.where(new.notna(), table[column])
        out.tables[name] = table.assign(**{column: changed})
        kept = [str(w) for w in words if w not in names]
        if kept:
            out.log.append(
                f"{name}: these words of {column!r} did not change: "
                f"{', '.join(kept)}."
            )
        return out

    def _find(self, column: str) -> tuple[str, str]:
        """Return the table that has a column."""
        name, _, short = column.partition(".")
        if name in self.tables and short in self.tables[name]:
            return name, short
        held = [n for n, t in self.tables.items() if column in t]
        if len(held) == 1:
            return held[0], column
        if held:
            raise ValidationError(
                f"Several tables have {column!r}. Write "
                f"'{held[0]}.{column}'."
            )
        every = [
            c
            for t in self.tables.values()
            for c in t.columns
            if c not in _KEPT
        ]
        raise ValidationError(
            f"No table has a column {column!r}. Columns are: "
            f"{', '.join(map(str, every))}."
        )

    def _need_words(self, name: str, column: str) -> None:
        if pd.api.types.is_numeric_dtype(self.tables[name][column]):
            raise ValidationError(
                f"{column!r} has numbers. A column with words, such "
                "as rocks, is needed."
            )

    def _need_layers(self, name: str) -> None:
        if "from" not in self.tables[name]:
            raise ValidationError(
                f"The table {name!r} has readings, not layers. "
                "Columns `from` and `to` are needed."
            )

    # The places in the ground.

    def _find_paths(self, holes: Iterable[str]) -> dict[str, Any]:
        """Return the depths and directions of some boreholes."""
        self._refuse("collars", "directions")
        some = self.collars[self.collars["hole"].isin(set(holes))]
        given = self.directions
        if given is not None:
            given = given[given["hole"].isin(set(some["hole"]))]
            given = None if given.empty else given
        return _read_directions(some, given, None, [])

    def _go_down(self, holes: pd.Series, depth: NDArray) -> NDArray:
        """Return east, north and down from the collar."""
        out = np.full((len(holes), 3), np.nan)
        paths = self._find_paths(holes)
        depth = np.asarray(depth, dtype=float)
        places = holes.reset_index(drop=True).groupby(holes.to_numpy())
        for hole, rows in places.indices.items():
            out[rows] = _follow(*paths[hole], depth[rows])
        return out

    def locate(self, hole: str, depth: ArrayLike) -> pd.DataFrame:
        """Return the places of some depths of a borehole.

        Between two measured directions, the borehole follows an arc
        of a circle (method of the minimum curvature).

        Parameters
        ----------
        hole : str
            Name of the borehole.
        depth : float or array-like
            Depths along the borehole (m).

        Returns
        -------
        DataFrame
            ``depth``, ``easting``, ``northing``, ``elevation``, and
            ``down``: the vertical depth under the collar (m).
        """
        top = self._get(hole)
        depth = np.atleast_1d(np.asarray(depth, dtype=float))
        if not np.isfinite(depth).all() or depth.min() < 0:
            raise ValidationError("`depth` must be 0 or more (m).")
        if depth.max() > top["length"] + OVER:
            raise ValidationError(
                f"The borehole {hole!r} ends at {top['length']:g} m."
            )
        names = pd.Series([hole] * len(depth))
        move = self._go_down(names, depth)
        return pd.DataFrame(
            {
                "depth": depth,
                "easting": top["easting"] + move[:, 0],
                "northing": top["northing"] + move[:, 1],
                "elevation": top["elevation"] - move[:, 2],
                "down": move[:, 2],
            }
        )

    def _get(self, hole: str) -> pd.Series:
        rows = self.collars[self.collars["hole"] == str(hole)]
        if rows.empty:
            raise ValidationError(
                f"No borehole is called {hole!r}."
                f"{closest(str(hole), self.names)}"
            )
        return rows.iloc[0]

    @validate_params({"table": [str]})
    def place(self, table: str) -> pd.DataFrame:
        """Give a place in the ground to each row of a table.

        Parameters
        ----------
        table : str
            Name of the table.

        Returns
        -------
        DataFrame
            The table with ``easting``, ``northing`` and ``elevation``
            (m) of the middle of each layer or of each reading, and
            ``down``: its vertical depth under the collar (m).
        """
        if table not in self.tables:
            raise ValidationError(
                f"No table is called {table!r}. Tables are: "
                f"{', '.join(self.tables)}."
            )
        self._refuse(table)
        out = self.tables[table].copy()
        middle = out["depth"] if "depth" in out else None
        if "from" in out:
            middle = (out["from"] + out["to"]) / 2
        move = self._go_down(out["hole"], middle.to_numpy())
        top = self.collars.set_index("hole").loc[out["hole"]]
        for i, name in enumerate(("easting", "northing")):
            out[name] = top[name].to_numpy() + move[:, i]
        out["elevation"] = top["elevation"].to_numpy() - move[:, 2]
        out["down"] = move[:, 2]
        return out

    # The tables together.

    def join(self, *names: str) -> pd.DataFrame:
        """Join several tables in one, cut at all their limits.

        A rock of 10 m with five samples gives five rows, each one
        with the rock and the grade. The readings of a log are
        averaged over each row.

        Parameters
        ----------
        *names : str
            Tables to join. By default, all. One of them has layers.

        Returns
        -------
        DataFrame
            ``hole``, ``from``, ``to`` and the columns of the tables.
            A name that two tables share starts with that of its
            table. What a table does not cover is empty.
        """
        names = names or tuple(self.tables)
        for name in names:
            if name not in self.tables:
                raise ValidationError(
                    f"No table is called {name!r}. Tables are: "
                    f"{', '.join(self.tables)}."
                )
        self._refuse(*names)
        return join_tables({n: self.tables[n] for n in names})

    @validate_params({"column": [str], "by": [str]})
    def summarize(self, column: str, by: str) -> pd.DataFrame:
        """Return the mean of a column in each rock.

        Parameters
        ----------
        column : str
            Column with numbers, such as a grade or a log.
        by : str
            Column with words, such as ``"rock"``.

        Returns
        -------
        DataFrame
            One row for each word, the longest first: number of
            ``boreholes``, ``metres`` drilled, metres ``measured``,
            and the ``mean``, ``low`` and ``high`` values. A layer of
            2 m counts twice as much as one of 1 m.
        """
        table, short = self._find(column)
        other, word = self._find(by)
        self._need_layers(other)
        self._need_words(other, word)
        self._refuse(table, other)
        if not pd.api.types.is_numeric_dtype(
            self.tables[table][short]
        ):
            raise ValidationError(f"{column!r} has no numbers.")
        parts = {
            other: self.tables[other][["hole", "from", "to", word]],
        }
        first = "depth" if "depth" in self.tables[table] else "from"
        depths = ["depth"] if first == "depth" else ["from", "to"]
        values = self.tables[table][["hole", *depths, short]]
        if table == other:
            joined = values.assign(**{word: parts[other][word]})
        else:
            joined = join_tables({**parts, table: values})
        if short == word or short not in joined:
            raise ValidationError(
                "`column` and `by` must have different names."
            )
        return summarize(joined, short, word)

    @validate_params(
        {
            "column": [str],
            "min_thickness": NOT_NEGATIVE,
            "max_distance": [*POSITIVE, None],
        }
    )
    def find_top(
        self,
        rocks: str | Sequence[str],
        column: str = "rock",
        *,
        min_thickness: float = 0.0,
        line: ArrayLike | None = None,
        max_distance: float | None = None,
    ) -> pd.DataFrame:
        """Find where a rock begins in each borehole.

        The table goes to ``boreholes=`` of
        :class:`~watex.QuarryEstimate` and
        :class:`~watex.TargetBodies`. With ``line``, it goes to
        :meth:`ERT.refine <watex.ERT.refine>`.

        Parameters
        ----------
        rocks : str or list of str
            The rock, or several that count as one.
        column : str, default="rock"
            Column that holds it.
        min_thickness : float, default=0.0
            Leave out thinner layers of it (m, along the borehole),
            such as blocks in a laterite. A borehole that stops in
            the rock has reached it, whatever the thickness.
        line : array-like of (easting, northing), optional
            Points of a line of measurements, from its start (m).
        max_distance : float, optional
            Leave out the boreholes that are farther from the line
            (m).

        Returns
        -------
        DataFrame
            ``hole``, ``easting`` and ``northing`` of the top of the
            rock, ``top``: its vertical depth, and ``bottom``: that of
            the end of the log (m). The top is empty when the borehole
            did not meet the rock. A borehole without a log is left
            out, because it says nothing. With ``line``, there are
            also ``x``: the distance along the line, ``distance`` from
            it, and ``rock_depth``.
        """
        name, column = self._find(column)
        self._need_layers(name)
        self._need_words(name, column)
        self._refuse(name)
        rocks = _list(rocks)
        table = self.tables[name]
        words = list(table[column].dropna().unique())
        for rock in rocks:
            if rock not in words:
                raise ValidationError(
                    f"No row of {column!r} is {rock!r}."
                    f"{closest(rock, words)}"
                )
        out = find_first(table, column, rocks, min_thickness)
        return self._put_down(out, line, max_distance)

    def _put_down(
        self,
        out: pd.DataFrame,
        line: ArrayLike | None,
        max_distance: float | None,
    ) -> pd.DataFrame:
        """Turn depths along the boreholes into places."""
        at = out["top"].fillna(out["bottom"]).to_numpy()
        move = self._go_down(out["hole"], at)
        last = self._go_down(out["hole"], out["bottom"].to_numpy())
        top = self.collars.set_index("hole").loc[out["hole"]]
        out["top"] = np.where(out["top"].isna(), np.nan, move[:, 2])
        out["bottom"] = last[:, 2]
        for i, place in enumerate(("easting", "northing")):
            values = top[place].to_numpy() + move[:, i]
            out.insert(i + 1, place, values)
        if line is not None:
            return put_on_line(out, line, max_distance)
        if max_distance is not None:
            raise ValidationError("`max_distance` needs `line`.")
        return out

    # Geotechnical coring.

    def _need_numbers(self, column: str) -> tuple[str, str]:
        name, short = self._find(column)
        if not pd.api.types.is_numeric_dtype(self.tables[name][short]):
            raise ValidationError(f"{column!r} has no numbers.")
        return name, short

    @validate_params(
        {
            "recovery": [str],
            "rqd": [str, None],
            "solid": [str, None],
            "fractures": [str, None],
            "strength": [str, None],
            "point_load": [str, None],
            "factor": POSITIVE,
            "unit": [StrOptions(["percent", "m"])],
        }
    )
    def describe_core(
        self,
        recovery: str = "recovery",
        rqd: str | None = None,
        *,
        solid: str | None = None,
        fractures: str | None = None,
        strength: str | None = None,
        point_load: str | None = None,
        factor: float = 24.0,
        unit: str = "percent",
    ) -> pd.DataFrame:
        """Describe each run of core, for a quarry or a foundation.

        A run is the length that the driller cores before pulling the
        core out. The recovery, the RQD and the fractures say how
        broken the rock is, and the strength how hard it is.

        Parameters
        ----------
        recovery : str, default="recovery"
            Column with the core recovered in each run.
        rqd : str, optional
            Column with the core in pieces of 10 cm or more.
        solid : str, optional
            Column with the core in full cylinders, of any length.
        fractures : str, optional
            Column with the number of natural fractures in the run.
        strength : str, optional
            Column with the compressive strength (MPa). It can be in
            another table, with ``depth`` or with layers. The mean of
            each run is used.
        point_load : str, optional
            Column with the point load index Is50 (MPa), if there is
            no ``strength``. It is multiplied by ``factor``.
        factor : float, default=24.0
            Strength divided by the point load index. It changes with
            the rock, usually from 20 to 25: measure it on a few
            samples.
        unit : {"percent", "m"}, default="percent"
            Unit of ``recovery``, ``rqd`` and ``solid``. With
            ``"m"``, they are divided by the length of the run.

        Returns
        -------
        DataFrame
            One row for each run: ``hole``, ``from``, ``to`` and
            ``length`` (m), ``recovery``, ``solid`` and ``rqd``
            (percent), ``rqd_class``, ``fractures_per_m``,
            ``strength`` (MPa) and its ``strength_class``. Only what
            you gave is there, then the columns with words of the same
            table, such as the rock.

        See Also
        --------
        core_quality : One row for each borehole.
        find_sound_rock : The depth where the good rock begins.
        """
        if strength is not None and point_load is not None:
            raise ValidationError(
                "Give `strength` or `point_load`, not both."
            )
        name, column = self._need_numbers(recovery)
        self._need_layers(name)
        wanted = {"recovery": column}
        for key, given in (
            ("rqd", rqd),
            ("solid", solid),
            ("fractures", fractures),
        ):
            if given is None:
                continue
            other, short = self._need_numbers(given)
            if other != name:
                raise ValidationError(
                    f"{given!r} must be in the table of {recovery!r}, "
                    "because it belongs to the same runs."
                )
            wanted[key] = short
        self._refuse(name)
        table = self.tables[name]
        kept = [
            c
            for c in table.columns.drop(["hole", "from", "to"])
            if not pd.api.types.is_numeric_dtype(table[c])
            and c not in _DESCRIBED
        ]
        runs = table[["hole", "from", "to", *kept]].copy()
        for key, short in wanted.items():
            runs[key] = table[short]
        hard = None
        given = point_load if strength is None else strength
        if given is not None:
            other, short = self._need_numbers(given)
            self._refuse(other)
            hard = put_on_runs(runs, self.tables[other], short)
            if strength is None:
                hard = hard * factor
        return describe_runs(runs, unit == "m", hard)

    @validate_params(
        {
            "least": [dict, None],
            "most": [dict, None],
            "min_length": NOT_NEGATIVE,
            "max_gap": NOT_NEGATIVE,
            "optional": ["array-like", str],
            "max_distance": [*POSITIVE, None],
        }
    )
    def find_sound_rock(
        self,
        least: Mapping[str, float] | None = None,
        most: Mapping[str, float] | None = None,
        *,
        min_length: float = 3.0,
        max_gap: float = 1.5,
        optional: Sequence[str] | str = (),
        line: ArrayLike | None = None,
        max_distance: float | None = None,
    ) -> pd.DataFrame:
        """Find where the good rock begins, from tests on the core.

        The name of a rock does not say if it is good: a granite can
        be broken over its first metres. Here, the rock is good where
        the tests agree with your limits. The table goes to
        ``boreholes=`` of :class:`~watex.QuarryEstimate`.

        Parameters
        ----------
        least : dict, optional
            Lowest values of a good rock: ``{"recovery": 75, "RQD":
            25, "strength": 50}``. By default, the RQD must be 25 or
            more, if a column has this name.
        most : dict, optional
            Highest values, such as those of the laboratory for
            aggregates: ``{"LA": 30, "MDE": 20}``.
        min_length : float, default=3.0
            Shortest length of good rock that counts (m, along the
            borehole). A thinner one can be a boulder. A borehole that
            stops in the good rock has reached it.
        max_gap : float, default=1.5
            Poor rock that can stay inside this length (m), such as
            one bad run.
        optional : list of str, default=()
            Tests that were not made everywhere, such as those of a
            laboratory: ``["LA"]``. A part without them is judged by
            the others. A part without another test is poor, because
            nobody knows what it is.
        line : array-like of (easting, northing), optional
            As in :meth:`find_top`.
        max_distance : float, optional
            As in :meth:`find_top`.

        Returns
        -------
        DataFrame
            ``hole``, ``easting``, ``northing``, ``top`` and
            ``bottom`` as in :meth:`find_top`, then ``sound``: the
            metres of good rock under the top, along the borehole, and
            ``waste``: the part of the rock under the top that is poor
            (from 0 to 1). The top is empty when the borehole did not
            meet the good rock.

        Notes
        -----
        The limits depend on what the rock is for, and on the rules of
        your country. Those of WATex are only a start: 25 is the RQD
        under which Deere calls a rock "very poor".
        """
        judged = self._judge_core(least, most, optional)
        out = find_sound(judged, max_gap, min_length)
        return self._put_down(out, line, max_distance)

    def _judge_core(
        self,
        least: Mapping[str, float] | None,
        most: Mapping[str, float] | None,
        optional: Sequence[str] | str,
    ) -> pd.DataFrame:
        """Say if each part of the core agrees with the limits."""
        if not least and not most:
            held = [
                f"{name}.{column}"
                for name, table in self.tables.items()
                for column in table.columns
                if str(column).lower() == "rqd"
            ]
            if len(held) != 1:
                raise ValidationError(
                    "Give the limits of a good rock in `least` or "
                    "`most`, such as least={'recovery': 75}."
                )
            least = {held[0]: 25.0}
        optional = _list(optional)
        given = [*(least or {}), *(most or {})]
        for name in optional:
            if name not in given:
                raise ValidationError(
                    f"`optional` has {name!r}, which has no limit in "
                    "`least` or `most`."
                )
        tests = []
        for limits, lowest in ((least, True), (most, False)):
            for column, limit in (limits or {}).items():
                name, short = self._need_numbers(column)
                self._refuse(name)
                if not np.isfinite(limit):
                    raise ValidationError(
                        f"The limit of {column!r} must be a number."
                    )
                tests.append(
                    (
                        *(name, short, float(limit), lowest),
                        column in optional,
                    )
                )
        return judge_core(self.tables, tests)

    # Ore.

    @validate_params(
        {
            "column": [str],
            "cutoff": NUMBER,
            "max_gap": NOT_NEGATIVE,
            "min_length": NOT_NEGATIVE,
            "strike": [*NUMBER, None],
            "dip": [*NUMBER, None],
        }
    )
    def intervals(
        self,
        column: str,
        cutoff: float,
        *,
        max_gap: float = 3.0,
        min_length: float = 0.0,
        strike: float | None = None,
        dip: float | None = None,
    ) -> pd.DataFrame:
        """Return the rich parts of the boreholes.

        Parameters
        ----------
        column : str
            Column with the grade, such as ``"Cu"``.
        cutoff : float
            Lowest grade of a rich sample.
        max_gap : float, default=3.0
            Poor ground, or ground without a sample, that can stay
            inside an interval (m).
        min_length : float, default=0.0
            Leave out shorter intervals (m).
        strike : float, optional
            Direction of the body on the map (degrees from the
            north). The body goes down to the right of it.
        dip : float, optional
            Angle of the body under the horizontal (degrees).

        Returns
        -------
        DataFrame
            ``hole``, ``from``, ``to``, ``metres`` along the borehole,
            ``assayed``: the part of it with a grade (from 0 to 1),
            the mean of ``column`` and of the other columns with
            numbers of the same table. With ``strike`` and ``dip``,
            ``true_thickness``: the thickness at a right angle to the
            body (m).

        Notes
        -----
        A part without a sample counts as ground without metal in the
        mean, because nobody knows what is in it.
        """
        name, column = self._find(column)
        self._need_layers(name)
        self._refuse(name)
        table = self.tables[name]
        if not pd.api.types.is_numeric_dtype(table[column]):
            raise ValidationError(f"{column!r} has no numbers.")
        if (strike is None) != (dip is None):
            raise ValidationError("Give both `strike` and `dip`.")
        if dip is not None and not 0 <= dip <= 90:
            raise ValidationError(
                f"`dip` must be from 0 to 90 degrees, got {dip:g}."
            )
        out = find_intervals(table, column, cutoff, max_gap)
        out = out[out["metres"] >= min_length]
        out = out.reset_index(drop=True)
        if strike is None or out.empty:
            if strike is not None:
                out["true_thickness"] = np.empty(0)
            return out
        side, fall = np.radians([strike + 90, dip])
        across = np.array(
            [
                np.sin(fall) * np.sin(side),
                np.sin(fall) * np.cos(side),
                -np.cos(fall),
            ]
        )
        # The part of the way through the body at a right angle to it.
        way = self._go_down(out["hole"], out["to"].to_numpy())
        way -= self._go_down(out["hole"], out["from"].to_numpy())
        out.insert(4, "true_thickness", np.abs(way @ across))
        return out

    @validate_params(
        {
            "recovery": [str],
            "rqd": [str, None],
            "grade": [str, None],
            "least": NOT_NEGATIVE,
        }
    )
    def core_quality(
        self,
        recovery: str = "recovery",
        rqd: str | None = None,
        *,
        grade: str | None = None,
        least: float = 90.0,
    ) -> pd.DataFrame:
        """Say how much of the core was recovered, in each borehole.

        A grade measured on half of the core is a guess for the other
        half. The part that is lost is often the soft one, which can
        be the richest or the poorest.

        Parameters
        ----------
        recovery : str, default="recovery"
            Column with the core recovered (percent of each run).
        rqd : str, optional
            Column with the rock quality designation: the part of the
            core in pieces of 10 cm or more (percent).
        grade : str, optional
            Column with a grade, to see if it changes with the
            recovery.
        least : float, default=90.0
            Recovery under which a run is poor (percent).

        Returns
        -------
        DataFrame
            One row for each borehole, and the last one for all:
            ``metres``, mean ``recovery``, ``poor``: part of the
            metres under ``least`` (from 0 to 1). With ``rqd``, its
            mean and its class. With ``grade``, the mean grade in the
            good and in the poor parts, and their rank
            ``correlation``.
        """
        name, column = self._find(recovery)
        self._need_layers(name)
        self._refuse(name)
        names = {name: {"recovery": column}}
        for key, given in (("rqd", rqd), ("grade", grade)):
            if given is not None:
                other, short = self._find(given)
                self._need_layers(other)
                self._refuse(other)
                names.setdefault(other, {})[key] = short
        parts = {}
        for other, wanted in names.items():
            table = self.tables[other]
            for short in wanted.values():
                if not pd.api.types.is_numeric_dtype(table[short]):
                    raise ValidationError(f"{short!r} has no numbers.")
            some = table[["hole", "from", "to", *wanted.values()]]
            some.columns = ["hole", "from", "to", *wanted]
            parts[other] = some
        return measure_core(join_tables(parts), least)

    @validate_params(
        {
            "grade": [str],
            "missing": [StrOptions(["skip", "zero"])],
        }
    )
    def to_drillholes(
        self, grade: str, *, missing: str = "skip"
    ) -> Drillholes:
        """Give a grade to :class:`~watex.OreEstimate`.

        Parameters
        ----------
        grade : str
            Column with the grade, such as ``"Cu"``. A column
            ``density`` of the same table goes with it.
        missing : {"skip", "zero"}, default="skip"
            As in :func:`~watex.make_drillholes`.

        Returns
        -------
        Drillholes
            The boreholes with this grade.
        """
        name, column = self._find(grade)
        self._need_layers(name)
        self._refuse(name, "collars", "directions")
        return make_drillholes(
            self.collars[["hole", *COLLAR]],
            self.tables[name],
            grade=column,
            directions=self.directions,
            missing=missing,
        )

    @validate_params({"column": [str]})
    def to_layers(self, column: str = "rock") -> pd.DataFrame:
        """Give the rocks to :class:`~watex.View3D`.

        Parameters
        ----------
        column : str, default="rock"
            Column with the rocks.

        Returns
        -------
        DataFrame
            ``name``, ``easting``, ``northing``, ``top``, ``bottom``
            and ``rock``, for ``boreholes=`` of ``View3D``. The depths
            are vertical, and an inclined borehole is drawn upright at
            the place of its collar.
        """
        name, column = self._find(column)
        self._need_layers(name)
        self._need_words(name, column)
        self._refuse(name)
        table = self.tables[name].dropna(subset=[column])
        holes = table["hole"]
        top = self.collars.set_index("hole").loc[holes]
        ends = [
            self._go_down(holes, table[c].to_numpy())[:, 2]
            for c in ("from", "to")
        ]
        out = pd.DataFrame(
            {
                "name": holes.to_numpy(),
                "easting": top["easting"].to_numpy(),
                "northing": top["northing"].to_numpy(),
                "top": ends[0],
                "bottom": ends[1],
                "rock": table[column].to_numpy(),
            }
        )
        return out.dropna(subset=["easting", "northing"])

    # Water.

    @validate_params({"screens": [str], "inflows": [str]})
    def check_screens(
        self, screens: str = "construction", inflows: str = "inflows"
    ) -> pd.DataFrame:
        """Compare the screens with the depths where water came.

        A borehole can be dry in a good aquifer when its screens are
        beside the fractures.

        Parameters
        ----------
        screens : str, default="construction"
            Table of the tubes: ``from``, ``to`` and ``part``, with
            ``"screen"`` (or ``"crépine"``, ``"slotted"``) where the
            water can enter.
        inflows : str, default="inflows"
            Table of the inflows: ``depth``, or ``from`` and ``to``,
            and ``flow`` if it was measured.

        Returns
        -------
        DataFrame
            One row for each borehole: ``screen``: metres of screen,
            number of ``inflows``, how many are ``open``: in front of
            a screen, ``share``: the part of the flow that they give
            (from 0 to 1), ``missed``: depths of the others, and
            ``above_water``: metres of screen above the static level,
            if ``static_level`` is in the collars.
        """
        for name in (screens, inflows):
            if name not in self.tables:
                raise ValidationError(
                    f"No table is called {name!r}. Tables are: "
                    f"{', '.join(self.tables)}."
                )
        self._need_layers(screens)
        self._refuse(screens, inflows)
        return compare_screens(
            self.tables[screens], self.tables[inflows], self.collars
        )

    # The figures.

    def _paint(
        self,
        shown: Iterable[tuple[str, str]],
        colors: Mapping[str, str] | None,
        patterns: Mapping[str, str] | bool,
    ) -> dict[tuple[str, str], dict[str, Paint]]:
        """Return the paints of the columns that hold words.

        They come from all the boreholes, so a rock has one color.
        """
        off = patterns is False
        marks = {} if isinstance(patterns, bool) else patterns
        out = {}
        taken: set[str] = set()
        for name, column in shown:
            values = self.tables[name][column]
            if pd.api.types.is_numeric_dtype(values):
                continue
            words = list(values.dropna().unique())
            paints = paint_words(words, colors or {}, marks, taken)
            if off:
                paints = {
                    w: Paint(p.color, "") for w, p in paints.items()
                }
            out[name, column] = paints
        return out

    @validate_params(
        {
            "log": [list, tuple, str],
            "bars": [list, tuple, str],
            "cutoffs": [dict, None],
            "units": [dict, None],
            "colors": [dict, None],
            "patterns": ["boolean", dict],
            "names": [StrOptions(["legend", "inside", "both"])],
            "widths": [dict, None],
            "step": [*POSITIVE, None],
            "height": POSITIVE,
            "title": [str, None],
            "vertical": YES_NO,
        }
    )
    def plot(
        self,
        hole: str | None = None,
        columns: Sequence[str] | None = None,
        *,
        log: Sequence[str] | str = (),
        bars: Sequence[str] | str = (),
        cutoffs: Mapping[str, float] | None = None,
        units: Mapping[str, str] | None = None,
        colors: Mapping[str, str] | None = None,
        patterns: Mapping[str, str] | bool = True,
        names: str = "legend",
        widths: Mapping[str, float] | None = None,
        limits: tuple[float, float] | None = None,
        step: float | None = None,
        height: float = 7.0,
        title: str | None = None,
        vertical: bool = False,
        figure: Figure | None = None,
    ) -> Figure:
        """Draw the log of a borehole.

        Words are drawn as colors with the pattern of the rock, and
        numbers as a curve.

        Parameters
        ----------
        hole : str, optional
            The borehole. By default, the first one.
        columns : list of str, optional
            Columns to draw, from left to right. By default, all.
        log : list of str, optional
            Columns with a logarithmic axis.
        bars : list of str, optional
            Columns drawn as bars, such as a grade.
        cutoffs : dict, optional
            Values to compare with: ``{"Cu": 0.3}``. What is above is
            red.
        units : dict, optional
            Units for the titles: ``{"Cu": "%"}``.
        colors : dict, optional
            Your colors: ``{"granite": "pink"}``. A rock has the same
            color in all the boreholes.
        patterns : bool or dict, default=True
            Draw the usual patterns, or yours: ``{"granite": "dots"}``.
            They are ``"dots"``, ``"circles"``, ``"dashes"``,
            ``"dash-dots"``, ``"crosses"``, ``"x"``, ``"lines"``,
            ``"cracks"``, ``"waves"``, ``"bricks"``, ``"triangles"``,
            ``"ticks"``, ``"roots"`` and ``""``.
        names : {"legend", "inside", "both"}, default="legend"
            Where the names of the rocks are written. Inside, a thin
            layer has no name.
        widths : dict, optional
            Widths of some columns (inches).
        limits : (float, float), optional
            First and last depth to draw (m).
        step : float, optional
            Distance between two depths of the axis (m).
        height : float, default=7.0
            Height of the figure (inches).
        title : str, optional
            Title. By default, the name of the borehole.
        vertical : bool, default=False
            Draw vertical depths, and not those along the borehole.
        figure : matplotlib Figure, optional
            Draw in this figure, such as that of a window. Its size
            stays, and ``height`` is not used.

        Returns
        -------
        matplotlib Figure
        """
        hole = self.names[0] if hole is None else str(hole)
        top = self._get(hole)
        if columns is None:
            shown = [
                (n, c)
                for n, t in self.tables.items()
                for c in t.columns
                if c not in _KEPT and not str(c).endswith("_limit")
            ]
        else:
            shown = [self._find(c) for c in _list(columns)]
        if not shown:
            raise ValidationError("There is no column to draw.")
        self._refuse(*{n for n, _ in shown})
        if not np.isfinite(top["length"]):
            raise ValidationError(f"The borehole {hole!r} is empty.")
        _check_patterns(patterns)
        style = LogStyle(
            logs=[self._find(c) for c in _list(log)],
            bars=[self._find(c) for c in _list(bars)],
            cutoffs={
                self._find(c): float(v)
                for c, v in (cutoffs or {}).items()
            },
            units=units or {},
            widths=widths or {},
            names=names,
            limits=limits,
            step=step,
            height=height,
            title=title,
            vertical=vertical,
        )

        def turn(depth: ArrayLike) -> NDArray:
            depth = np.asarray(depth, dtype=float)
            if not vertical:
                return depth
            holes = pd.Series([hole] * len(depth), dtype=object)
            return self._go_down(holes, depth)[:, 2]

        return draw_log(
            *(self.tables, hole, shown),
            *(self._paint(shown, colors, patterns), top["length"]),
            *(style, turn, figure),
        )

    @validate_params(
        {
            "column": [str],
            "max_distance": [*POSITIVE, None],
            "colors": [dict, None],
            "patterns": ["boolean", dict],
            "width": [*POSITIVE, None],
            "stretch": [*POSITIVE, None],
            "flat": YES_NO,
            "title": [str, None],
        }
    )
    def plot_line(
        self,
        line: ArrayLike,
        column: str = "rock",
        *,
        max_distance: float | None = None,
        colors: Mapping[str, str] | None = None,
        patterns: Mapping[str, str] | bool = True,
        width: float | None = None,
        stretch: float | None = None,
        flat: bool = False,
        title: str | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the boreholes along a line, each one where it is.

        An inclined borehole is drawn inclined, as it is seen from
        the side of the line.

        Parameters
        ----------
        line : array-like of (easting, northing)
            Points of the line, from its start (m).
        column : str, default="rock"
            Column with words to draw.
        max_distance : float, optional
            Leave out the boreholes that start farther from the line
            (m).
        colors, patterns : dict, optional
            As in :meth:`plot`.
        width : float, optional
            Width of a borehole, in metres of the line.
        stretch : float, optional
            Vertical metres drawn for each horizontal one: 1 is the
            true shape. By default, the section fills the figure.
        flat : bool, default=False
            Start all the boreholes at the same level, for a site
            without elevations.
        title : str, optional
            Title of the figure.
        ax : matplotlib Axes, optional
            Axes to draw on.

        Returns
        -------
        matplotlib Axes
        """
        name, column = self._find(column)
        self._need_layers(name)
        self._need_words(name, column)
        self._refuse(name)
        _check_patterns(patterns)
        table = self.tables[name].dropna(subset=[column])
        collars = self.collars[
            self.collars["hole"].isin(table["hole"])
        ]
        on_line = put_on_line(
            collars[
                ["hole", "easting", "northing", "elevation"]
            ].assign(top=0.0),
            line,
            max_distance,
        )
        if on_line.empty:
            raise ValidationError(
                "No borehole with coordinates is near this line."
            )
        if not flat and on_line["elevation"].isna().any():
            raise ValidationError(
                "Some collars have no elevation. Use flat=True to "
                "draw all the boreholes from the same level."
            )
        traces = []
        for row in on_line.itertuples():
            some = table[table["hole"] == row.hole]
            base = 0.0 if flat else row.elevation
            cuts = np.linspace(0, 1, 7)
            start = some["from"].to_numpy()
            end = some["to"].to_numpy()
            depth = np.append(
                0.0, (start[:, None] + np.outer(end - start, cuts))
            )
            holes = pd.Series([row.hole] * len(depth))
            move = self._go_down(holes, depth)
            place = pd.DataFrame(
                {
                    "easting": row.easting + move[:, 0],
                    "northing": row.northing + move[:, 1],
                    "top": 0.0,
                }
            )
            x = put_on_line(place, line, None)["x"].to_numpy()
            level = base - move[:, 2]
            layers = [
                (
                    x[1:][7 * i : 7 * i + 7],
                    level[1:][7 * i : 7 * i + 7],
                    w,
                )
                for i, w in enumerate(some[column])
            ]
            traces.append(Trace(row.hole, x, level, layers))
        paints = self._paint([(name, column)], colors, patterns)
        return draw_along(
            traces,
            paints[name, column],
            title=title or "Boreholes along the line",
            width=width,
            stretch=stretch,
            flat=flat,
            ax=ax,
        )

    @validate_params(
        {
            "rock": [str, None],
            "screens": [str],
            "fill": [str, None],
            "inflows": [str, None],
            "flow_unit": [str],
            "info": [dict, None],
            "colors": [dict, None],
            "patterns": ["boolean", dict],
            "title": [str, None],
            "height": POSITIVE,
        }
    )
    def plot_well(
        self,
        hole: str | None = None,
        *,
        rock: str | None = "rock",
        screens: str = "construction",
        fill: str | None = None,
        inflows: str | None = None,
        test: PumpingTest | None = None,
        flow_unit: str = "m3/h",
        info: Mapping[str, object] | None = None,
        colors: Mapping[str, str] | None = None,
        patterns: Mapping[str, str] | bool = True,
        title: str | None = None,
        height: float = 8.0,
        figure: Figure | None = None,
    ) -> Figure:
        """Draw the technical sheet of a water borehole.

        Parameters
        ----------
        hole : str, optional
            The borehole. By default, the first one.
        rock : str or None, default="rock"
            Column with the rocks.
        screens : str, default="construction"
            Table of the tubes, as in :meth:`check_screens`. Its
            column ``diameter`` (mm) gives their width.
        fill : str, optional
            Table of what is around the tubes: ``from``, ``to`` and
            ``fill``, such as gravel or cement. By default,
            ``"fill"`` if it is there.
        inflows : str, optional
            Table of the inflows. By default, ``"inflows"`` if it is
            there.
        test : PumpingTest, optional
            A fitted test of this borehole.
        flow_unit : str, default="m3/h"
            Unit written after the flow of the inflows.
        info : dict, optional
            Other lines to write: ``{"Village": "Kadiola"}``.
        colors, patterns : dict, optional
            As in :meth:`plot`.
        title : str, optional
            Title. By default, the name of the borehole.
        height : float, default=8.0
            Height of the figure (inches).
        figure : matplotlib Figure, optional
            Draw in this figure, such as that of a window. Its size
            stays, and ``height`` is not used.

        Returns
        -------
        matplotlib Figure
        """
        hole = self.names[0] if hole is None else str(hole)
        top = self._get(hole)
        if screens not in self.tables:
            raise ValidationError(
                f"No table is called {screens!r}. Give the table of "
                "the tubes in `screens`."
            )
        self._need_layers(screens)
        tables = {"tubes": screens}
        for key, name, usual in (
            ("fill", fill, "fill"),
            ("inflows", inflows, "inflows"),
        ):
            if name is None and usual in self.tables:
                name = usual
            if name is None:
                continue
            if name not in self.tables:
                raise ValidationError(f"No table is called {name!r}.")
            tables[key] = name
        if "fill" in tables:
            self._need_layers(tables["fill"])
        column = None
        if rock is not None:
            tables["rocks"], column = self._find(rock)
            self._need_layers(tables["rocks"])
            self._need_words(tables["rocks"], column)
        self._refuse(*tables.values())
        paints = {}
        if column is not None:
            key = tables["rocks"], column
            paints = self._paint([key], colors, patterns)[key]
        return draw_sheet(
            top,
            {
                key: _keep(self.tables[name], {hole})
                for key, name in tables.items()
            },
            column,
            paints,
            test=test,
            flow_unit=flow_unit,
            info=info or {},
            title=title,
            height=height,
            figure=figure,
        )


# These names have their own meaning in every table.
_KEPT = ("hole", "from", "to", "depth", "collars", "directions")


def _list(given: Any) -> list[str]:
    if isinstance(given, str):
        return [given]
    return [str(one) for one in given]


def _check_patterns(patterns: Mapping[str, str] | bool) -> None:
    if isinstance(patterns, Mapping):
        for pattern in patterns.values():
            check_option(pattern, HATCHES, "patterns")


def _keep(table: pd.DataFrame, holes: set[str]) -> pd.DataFrame:
    return table[table["hole"].isin(holes)].reset_index(drop=True)


def _read_again(tables: list[Any]) -> dict[str, pd.DataFrame]:
    """Return the tables as they were given, to check names."""
    from ..interpretation._drillholes import _open

    return {
        str(i): _open(table, "tables")
        for i, table in enumerate(tables)
        if table is not None
    }
