from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import COUNT, Interval, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ..io._table import read_table
from ..utils.validation import (
    check_option,
    find_columns,
    normalize_name,
)
from ..water import WaterQuality
from ._checks import (
    CODES,
    DATES,
    EARTH,
    NUMBERS,
    TEXTS,
    WRONG,
    Issues,
    check_codes,
    check_coherence,
    check_dates,
    check_numbers,
    check_places,
    plain,
    to_radians,
)
from ._exchange import _DATES, _NUMBERS, _TEXTS, _to_platform
from ._table import join_names, read_villages

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ..api.typing import NDArray

_VILLAGE = ("village", "locality", "localité", "localite")
_OTHER_NAMES = {
    "statut": "status",
    "etat": "status",
    "état": "status",
    "nature": "type",
}
# What a list of water points should always say.
_NEEDED = (
    "longitude",
    "status",
    "type",
    "flow",
    "depth",
    "static_level",
    "observed",
)
_ANALYZED = {
    "ph": "ph",
    "conductivity": "conductivity",
    "turbidity": "turbidity",
    "nitrate": "nitrate",
    "tds": "tds",
}
# A ratio over the limit is near it from here.
_NEAR = 0.8
# Germs have no limit but zero, so their ratio is infinite.
_WORST_RATIO = 10.0
_YEAR = pd.Timedelta(days=366)


@register(
    "supply.points",
    summary="Check a list of water points and join them by village",
    status="experimental",
    assumptions=(
        "A point serves one village: the one that is named, or else "
        "the nearest."
    ),
)
@with_docs(SHARED_DOCS)
class WaterPoints(BaseSurveyModel):
    """Check a list of water points, then join them by village.

    A list that several teams filled has doubles, exchanged places
    and wrong units. WATex finds them, compares the analyses with the
    limits for health, and makes the table of villages that
    :class:`~watex.SupplyForecast` and :class:`~watex.PriorityIndex`
    need.

    Parameters
    ----------
    area : tuple of float, optional
        West, south, east and north of the area, in degrees. Without
        it, WATex looks for the points that are far from the others.
    near : float, default=10
        Two points closer than this can be the same one (m).
    reach : float, default=1000
        Largest distance between a village and its points (m), when
        the points do not name their village.
    partial : float, default=0.5
        Part of the flow that a ``"partially_functional"`` point
        gives, from 0 to 1.
    usual_flow : dict, optional
        Flow to use where nobody measured it, for each type of point,
        such as ``{"hand_dug_well": 0.5}`` (m3/h).
    words : dict, optional
        Words of your language for the state and the type of a point,
        such as ``{"funcional": "functional"}``. French and English
        are known.
    old_after : float, default=3
        Years after which a visit is old.
    limits : dict, optional
        National limits for health, as in
        :class:`~watex.WaterQuality`.
    %(verbose)s

    Attributes
    ----------
    site_ : ndarray of str
        Name of each point.
    status_ : ndarray of str
        ``"wrong value"``, ``"to check"`` or ``"no problem found"``.
    issues_ : DataFrame
        One row for each problem, with the value and what to do. A
        ``"wrong"`` value was emptied, a value ``"to check"`` was
        kept.
    completeness_ : Series
        Part of the points that have each value, from 0 to 1.
    alerts_ : DataFrame
        Substances above a limit for health, or near it (80 percent),
        the worst first.
    not_analyzed_ : list of str
        Points in use whose water has no analysis.
    villages_ : DataFrame or None
        One row for each village: number of points, flow, people for
        each point, distance, part of the flow that stays in the dry
        season, and ``quality_ratio``.
    data_ : DataFrame
        The points with the names and the words of WATex, without the
        wrong values. :func:`~watex.write_water4all` takes it.
    fit_log_ : list of str
        What WATex decided, and what is missing.

    Notes
    -----
    What is not known is never read as good. The flow of a village is
    empty when one of its points in use has no flow, or when nobody
    knows if a point works; ``flow_measured`` is then the part that is
    known. ``quality_ratio`` is empty when all the analyses are good
    but a point in use has none.

    ``distance`` is a straight line, so people walk more.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> points = pd.DataFrame(
    ...     {
    ...         "site": ["P1", "P2", "P3"],
    ...         "village": ["A", "A", "B"],
    ...         "longitude": [-5.2801, 6.8215, -5.3107],
    ...         "latitude": [6.8204, -5.2793, 6.8412],
    ...         "status": ["fonctionnel", "en panne", "functional"],
    ...         "flow": [4.2, 1.5, 3.0],
    ...     }
    ... )
    >>> area = (-6, 6, -5, 7)
    >>> model = wx.WaterPoints(area=area).fit(points)
    >>> model.issues_[["site", "problem"]].iloc[0].tolist()
    ['P2', 'longitude and latitude exchanged']
    >>> model.villages_["flow"].tolist()
    [4.2, 3.0]
    """

    _kind = "Water points"
    _results = {"site": "", "status": ""}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "area": "no_validation",
        "near": [Interval(Real, 0, 1000, closed="both")],
        "reach": [Interval(Real, 0, None, closed="neither")],
        "partial": [Interval(Real, 0, 1, closed="both")],
        "usual_flow": [Mapping, None],
        "words": [Mapping, None],
        "old_after": [Interval(Real, 0, None, closed="neither")],
        "limits": [Mapping, None],
    }

    def __init__(
        self,
        *,
        area: Sequence[float] | None = None,
        near: float = 10.0,
        reach: float = 1000.0,
        partial: float = 0.5,
        usual_flow: Mapping[str, float] | None = None,
        words: Mapping[str, str] | None = None,
        old_after: float = 3.0,
        limits: Mapping[str, float] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.area = area
        self.near = near
        self.reach = reach
        self.partial = partial
        self.usual_flow = usual_flow
        self.words = words
        self.old_after = old_after
        self.limits = limits
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        villages: SurveyLike | None = None,
        analyses: SurveyLike | None = None,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> WaterPoints:
        """Check the points and join them by village.

        Parameters
        ----------
        %(data_survey)s
            One row for each point: ``site``, ``longitude``,
            ``latitude``, ``status``, ``type``, ``flow``, ``village``
            and the other columns of
            :func:`~watex.write_water4all`. Analyses can be there
            too, such as ``nitrate``.
        villages : str, path-like or DataFrame, optional
            One row for each village: ``site``, ``population``, its
            place, and what a survey measured, such as
            ``queue_time``.
        analyses : str, path-like or DataFrame, optional
            Water analyses with the ``site`` of the point, and
            ``sampled`` if there are several dates.
        %(columns)s
        %(sheet)s

        Returns
        -------
        WaterPoints
            The fitted object.
        """
        area = self._check_area()
        flows = self._check_flows()
        words = dict(self.words or {})
        for word in words.values():
            check_option(
                word, [c for v in CODES.values() for c in v], "words"
            )
        table, log = read_table(data, sheet=sheet)
        frame = self._arrange(table, columns, log)
        groups = self._read_groups(villages, log)
        centers = None
        if groups is not None and {"longitude", "latitude"} <= set(
            groups
        ):
            centers = groups.dropna(subset=["longitude", "latitude"])
            centers = centers if len(centers) else None

        issues = Issues(frame["site"].to_numpy(dtype=object))
        twice = frame["site"].duplicated()
        issues.add(
            twice,
            "site",
            "name used twice",
            "Only the first row is used. Give each point its name.",
            level=WRONG,
        )
        check_numbers(frame, issues)
        check_codes(frame, issues, words)
        check_dates(frame, issues, self.old_after)
        check_places(
            frame, issues, near=self.near, area=area, centers=centers
        )
        check_coherence(frame, issues)
        for name in ("status", "type"):
            if name not in frame:
                frame[name] = None
        self._sort_points(frame, issues, groups, centers)

        found = issues.table()
        state = np.full(len(frame), "no problem found", dtype=object)
        state[found["row"].unique().astype(int)] = "to check"
        wrong = found.loc[found["level"] == WRONG, "row"].unique()
        state[wrong.astype(int)] = "wrong value"
        keep = ~twice.to_numpy()
        self.issues_ = found.drop(columns="row")
        self.status_ = state[keep]
        frame = frame[keep].reset_index(drop=True)
        self.site_ = frame["site"].to_numpy(dtype=object)

        ratios = self._compare(
            table[keep].reset_index(drop=True),
            frame,
            analyses,
            columns,
            log,
        )
        self.data_ = frame
        self.completeness_ = pd.Series(
            {
                n: float(frame[n].notna().mean())
                if n in frame
                else 0.0
                for n in _NEEDED
            },
            name="known",
        ).rename({"longitude": "place"})
        self.villages_ = self._join(frame, groups, ratios, flows, log)
        self._tell(log, groups)
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return the points, with the state of each one."""
        self._check_fitted()
        return self.data_.assign(check=self.status_)

    @validate_params({"n_problems": COUNT})
    def plot(
        self,
        view: str = "map",
        *,
        ax: Axes | None = None,
        n_problems: int = 12,
    ) -> Axes:
        """Draw the points on a map, or count the problems.

        Parameters
        ----------
        view : {"map", "problems"}, default="map"
            ``"map"`` shows the points that work, and those whose
            water passes a limit. ``"problems"`` counts what to
            correct.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.
        n_problems : int, default=12
            How many problems the second view shows.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_points, plot_problems

        self._check_fitted()
        check_option(view, ("map", "problems"), "view")
        if view == "map":
            if self.data_["longitude"].isna().all():
                raise ValidationError("No point has a place.")
            return plot_points(self, ax)
        return plot_problems(self, n_problems, ax)

    def _check_area(self) -> tuple[float, float, float, float] | None:
        if self.area is None:
            return None
        ends = np.asarray(self.area, dtype=float)
        if (
            ends.shape != (4,)
            or not np.isfinite(ends).all()
            or ends[0] >= ends[2]
            or ends[1] >= ends[3]
        ):
            raise ValidationError(
                "`area` needs west, south, east and north, in "
                f"degrees, got {self.area!r}."
            )
        west, south, east, north = map(float, ends)
        return west, south, east, north

    def _check_flows(self) -> dict[str, float]:
        given = dict(self.usual_flow or {})
        for name, value in given.items():
            check_option(name, CODES["type"], "usual_flow")
            if not 0 < value < np.inf:
                raise ValidationError(
                    f"The usual flow of {name!r} must be more than "
                    f"0, got {value!r}."
                )
        return given

    def _arrange(
        self,
        table: pd.DataFrame,
        columns: Mapping[str, str] | None,
        log: list[str],
    ) -> pd.DataFrame:
        """Give their WATex names to the columns of the points."""
        # The names of the platform have other units.
        ours = {normalize_name(t): f.name for t, f in _NUMBERS.items()}
        words = {
            normalize_name(t): n
            for t, n in {**_TEXTS, **_DATES}.items()
        }
        renamed = {}
        for column in table:
            name = normalize_name(column)
            if name in ours and name != normalize_name(ours[name]):
                part, _ = _to_platform(
                    pd.DataFrame(
                        {column: _soft_numbers(table[column])}
                    )
                )
                target = part.columns[0]
                field = _NUMBERS[target]
                table[column] = part[target] / field.factor
                renamed[column] = field.name
            elif name in words or name in _OTHER_NAMES:
                renamed[column] = words.get(name) or _OTHER_NAMES[name]
        for column, name in dict(columns or {}).items():
            renamed[column] = name
        given = {
            c: n
            for c, n in renamed.items()
            if n not in table or c in (columns or {})
        }
        place = next(
            (c for c in table if normalize_name(c) in _VILLAGE), None
        )
        # "village" is the name of the point only when it is alone.
        rest = table if place is None else table.drop(columns=place)
        names = [*TEXTS, *NUMBERS, *DATES]
        found, said = find_columns(rest, [], names, columns=given)
        log += said
        if "site" not in found:
            raise SurveyError(
                "The table needs the column 'site', the name of each "
                "water point."
            )
        frame = pd.DataFrame({n: table[c] for n, c in found.items()})
        frame["site"] = frame["site"].astype(str)
        if place is not None:
            frame["village"] = table[place].astype(object)
        return frame

    def _read_groups(
        self, villages: SurveyLike | None, log: list[str]
    ) -> pd.DataFrame | None:
        if villages is None:
            return None
        table, _ = read_table(villages)
        places = ["longitude", "latitude", "population"]
        out, said = read_villages(villages, places)
        log += [f"Villages: {text}" for text in said]
        for name, (low, high) in {
            "longitude": (-180, 180),
            "latitude": (-90, 90),
        }.items():
            if (
                name in out
                and not (
                    out[name].between(low, high) | out[name].isna()
                ).all()
            ):
                raise SurveyError(
                    f"The {name} of a village is not between {low} "
                    f"and {high} degrees."
                )
        # What a survey measured goes on to the forecast and the rank.
        for column in table:
            if column not in out and len(table) == len(out):
                out[column] = table[column].to_numpy()
        return out

    def _sort_points(
        self,
        frame: pd.DataFrame,
        issues: Issues,
        groups: pd.DataFrame | None,
        centers: pd.DataFrame | None,
    ) -> None:
        """Find the village of each point."""
        named = "village" in frame
        if not named:
            frame["village"] = None
        if groups is None:
            return
        words = {plain(v): v for v in groups["site"]}
        given = frame["village"]
        known = given.map(
            lambda v: None if pd.isna(v) else words.get(plain(v))
        )
        issues.add(
            given.notna() & known.isna(),
            "village",
            "village not in the table",
            "Write its name as in the table of the villages.",
            values=given,
        )
        frame["village"] = known.astype(object)
        free = given.isna() & frame["latitude"].notna()
        if centers is None or not free.any():
            return
        tree = BallTree(to_radians(centers), metric="haversine")
        away, place = tree.query(to_radians(frame[free]), k=1)
        names = centers["site"].to_numpy(dtype=object)[place[:, 0]]
        close = away[:, 0] * EARTH <= self.reach
        frame.loc[free, "village"] = np.where(close, names, None)
        far = np.zeros(len(frame), dtype=bool)
        far[np.flatnonzero(free)[~close]] = True
        issues.add(
            far,
            "village",
            "no village near",
            f"No village within {self.reach:g} m. Name its village, "
            "or change `reach`.",
        )

    def _compare(
        self,
        table: pd.DataFrame,
        frame: pd.DataFrame,
        analyses: SurveyLike | None,
        columns: Mapping[str, str] | None,
        log: list[str],
    ) -> pd.Series:
        """Compare the analyses with the limits for health."""
        parts = []
        lab = table.copy()
        sampled = frame.get("sampled")
        # An impossible value must not make an alert.
        for name in ("ph", "conductivity", "tds", "turbidity"):
            for column in lab:
                if normalize_name(column) == name and name in frame:
                    lab[column] = lab[column].where(
                        frame[name].notna()
                    )
        inside = self._analyze(lab, frame["site"], sampled, columns)
        if inside is not None:
            parts.append(inside)
            water, rows = inside[0], inside[2]
            for name, source in _ANALYZED.items():
                if name in frame and source in water.data_:
                    values = water.data_[source].to_numpy()
                    frame.loc[rows, name] = frame.loc[
                        rows, name
                    ].fillna(pd.Series(values, index=rows))
        if analyses is not None:
            other, _ = read_table(analyses)
            found, _ = find_columns(other, [], ["site"])
            if "site" not in found:
                raise SurveyError(
                    "The analyses need the column 'site', the name "
                    "of the water point."
                )
            sites = other[found["site"]].astype(str)
            date = next(
                (
                    c
                    for c in other
                    if normalize_name(c) in ("sampled", "date")
                ),
                None,
            )
            when = None
            if date is not None:
                when = pd.to_datetime(
                    other[date].astype("string"),
                    utc=True,
                    format="ISO8601",
                    errors="coerce",
                )
                if (when.isna() & other[date].notna()).any():
                    raise SurveyError(
                        f"`{date}` of the analyses must contain "
                        "dates such as 2026-12-22, with the year "
                        "first."
                    )
            lost = sorted(set(sites) - set(frame["site"]))
            if lost:
                log.append(
                    f"{len(lost)} site(s) of the analyses are not in "
                    f"the list of points: {join_names(lost)}."
                )
            more = self._analyze(other, sites, when, None)
            if more is None:
                raise SurveyError(
                    "The analyses have no substance that WATex knows."
                )
            parts.append(more)
        return self._find_alerts(parts, frame)

    def _analyze(
        self,
        lab: pd.DataFrame,
        sites: pd.Series,
        when: pd.Series | None,
        columns: Mapping[str, str] | None,
    ) -> tuple[WaterQuality, pd.DataFrame, pd.Index] | None:
        """Return the values compared with a limit, with the date."""
        from ..io._water import (
            _COUNTS,
            _OTHERS,
            EQUIVALENT,
            TRACES,
        )

        names = [*EQUIVALENT, *TRACES, *_OTHERS, *_COUNTS]
        ours = {c: n for c, n in (columns or {}).items() if n in names}
        found, _ = find_columns(lab, [], names, columns=ours)
        # The names of the platform, such as nitrate_mg_l.
        for column in lab:
            text = str(column).lower()
            if text in _NUMBERS and _NUMBERS[text].name in names:
                found.setdefault(_NUMBERS[text].name, column)
        if not found:
            return None
        chosen = lab[list(found.values())].copy()
        inverse = {c: n for n, c in found.items()}
        # A unit in the name of the column is kept.
        chosen.columns = [
            inverse[c] if str(c).lower() in _NUMBERS else c
            for c in chosen
        ]
        rows = chosen.index[chosen.notna().any(axis=1)]
        if not len(rows):
            return None
        chosen = chosen.loc[rows]
        chosen.insert(0, "site", sites.loc[rows].to_numpy())
        ours = {
            c: n for c, n in inverse.items() if c in chosen.columns
        }
        water = WaterQuality(limits=self.limits, verbose=0).fit(
            chosen.reset_index(drop=True), columns=ours
        )
        ratios = water.ratios_
        ratios = ratios[ratios["kind"] == "health"].copy()
        ratios["sampled"] = (
            pd.NaT
            if when is None
            else when.loc[rows].to_numpy()[ratios.index]
        )
        return water, ratios, rows

    def _find_alerts(
        self, parts: list[Any], frame: pd.DataFrame
    ) -> pd.Series:
        """Keep the worst value of the last year of each point."""
        names = [
            "site",
            "village",
            "substance",
            "value",
            "limit",
            "ratio",
            "alert",
            "sampled",
        ]
        in_use = ~frame["status"].isin(["non_functional", "abandoned"])
        self._in_use = in_use.to_numpy()
        tables = [p[1] for p in parts if len(p[1])]
        if not tables:
            self.alerts_ = pd.DataFrame(columns=names)
            self.not_analyzed_ = list(frame["site"][in_use])
            return pd.Series(np.nan, index=frame["site"])
        ratios = pd.concat(tables, ignore_index=True)
        ratios = ratios[ratios["site"].isin(set(frame["site"]))]
        ratios["sampled"] = pd.to_datetime(ratios["sampled"], utc=True)
        last = ratios.groupby("site")["sampled"].transform("max")
        # Germs and nitrate change with the season: look at one year.
        recent = ratios["sampled"].isna() | (
            ratios["sampled"] >= last - _YEAR
        )
        ratios = ratios[recent].sort_values(
            "ratio", ascending=False, kind="stable"
        )
        worst = ratios.drop_duplicates(["site", "substance"])
        village = dict(
            zip(frame["site"], frame["village"], strict=True)
        )
        table = worst[worst["ratio"] >= _NEAR].copy()
        table["village"] = table["site"].map(village)
        table["alert"] = np.where(
            table["ratio"] > 1, "above the limit", "near the limit"
        )
        self.alerts_ = table[names].reset_index(drop=True)
        analyzed = set(ratios["site"])
        self.not_analyzed_ = [
            s for s in frame["site"][in_use] if s not in analyzed
        ]
        top = ratios.groupby("site")["ratio"].max()
        return top.clip(upper=_WORST_RATIO).reindex(frame["site"])

    def _join(
        self,
        frame: pd.DataFrame,
        groups: pd.DataFrame | None,
        ratios: pd.Series,
        flows: dict[str, float],
        log: list[str],
    ) -> pd.DataFrame | None:
        """Make the table of the villages."""
        if groups is None:
            names = frame["village"].dropna().unique()
            if not len(names):
                return None
            groups = pd.DataFrame({"site": names})
        status = frame["status"].fillna("unknown")
        flow = (
            frame["flow"].copy()
            if "flow" in frame
            else pd.Series(np.nan, index=frame.index)
        )
        usual = frame["type"].map(flows).astype(float)
        filled = flow.isna() & usual.notna() & self._in_use
        if filled.any():
            log.append(
                f"{int(filled.sum())} point(s) without a measured "
                "flow have the usual flow of their type."
            )
        flow = flow.fillna(usual)
        flow = flow.where(
            status != "partially_functional", flow * self.partial
        )
        works = status.isin(
            ["functional", "partially_functional", "seasonal"]
        )
        ratio = ratios.to_numpy()
        rows = []
        for name in groups["site"]:
            here = (frame["village"] == name).to_numpy()
            use = here & works.to_numpy()
            unsure = here & (status == "unknown").to_numpy()
            known = flow[use].notna().all() and not unsure.any()
            total = float(flow[use].sum())
            seasonal = use & (status == "seasonal").to_numpy()
            tested = ratio[use]
            worst = (
                np.nanmax(tested)
                if np.isfinite(tested).any()
                else np.nan
            )
            if worst <= 1 and (np.isnan(tested).any() or unsure.any()):
                worst = np.nan
            rows.append(
                {
                    "site": name,
                    "points": int(here.sum()),
                    "points_in_use": int(use.sum()),
                    "points_unknown": int(unsure.sum()),
                    "flow": total if known and here.any() else np.nan,
                    "flow_measured": total,
                    "dry_season": 1 - flow[seasonal].sum() / total
                    if known and total > 0
                    else np.nan,
                    "quality_ratio": worst,
                }
            )
        table = pd.DataFrame(rows)
        self._add_access(table, groups, frame, works.to_numpy())
        # A measured value has priority over that of WATex.
        for name in groups:
            if name == "site":
                continue
            given = groups[name].reset_index(drop=True)
            if name in table and given.notna().any():
                log.append(
                    f"`{name}` of the table of villages has priority "
                    "over the value found from the points."
                )
                given = given.where(given.notna(), table[name])
            table[name] = given
        first = [
            n
            for n in ("site", "longitude", "latitude", "population")
            if n in table
        ]
        rest = [n for n in table if n not in first]
        return table[first + rest].dropna(axis=1, how="all")

    def _add_access(
        self,
        table: pd.DataFrame,
        groups: pd.DataFrame,
        frame: pd.DataFrame,
        works: NDArray,
    ) -> None:
        """Add the people for each point, and the distance."""
        if "population" in groups:
            people = groups["population"].to_numpy(dtype=float)
            used = table["points_in_use"].to_numpy()
            with np.errstate(divide="ignore", invalid="ignore"):
                each = people / used
            # Without any point, the problem is the worst.
            each = np.where(
                used == 0, np.maximum(people, 1000.0), each
            )
            sure = (table["points"] > 0) & (
                table["points_unknown"] == 0
            )
            table["people_per_point"] = np.where(sure, each, np.nan)
        if {"longitude", "latitude"} <= set(groups):
            where = works & frame["latitude"].notna().to_numpy()
            has = groups["latitude"].notna() & (
                groups["longitude"].notna()
            )
            table["distance"] = np.nan
            if where.any() and has.any():
                tree = BallTree(
                    to_radians(frame[where]), metric="haversine"
                )
                away, _ = tree.query(to_radians(groups[has]), k=1)
                table.loc[has.to_numpy(), "distance"] = (
                    away[:, 0] * EARTH
                ).round()

    def _tell(
        self, log: list[str], groups: pd.DataFrame | None
    ) -> None:
        wrong = int((self.issues_["level"] == WRONG).sum())
        if len(self.issues_):
            log.append(
                f"{len(self.issues_)} problem(s) found, and {wrong} "
                "wrong value(s) left out. See `issues_`."
            )
        if len(self.not_analyzed_):
            log.append(
                f"{len(self.not_analyzed_)} point(s) in use have no "
                "analysis compared with a limit for health: "
                f"{join_names(self.not_analyzed_)}. This does not "
                "mean that their water is good."
            )
        if self.villages_ is None:
            log.append(
                "The points do not name their village, so there is no "
                "table of villages. Add a column `village`, or give "
                "`villages` with their places."
            )
            return
        alone = self._in_use & self.data_["village"].isna()
        if alone.any():
            log.append(
                f"{int(alone.sum())} point(s) in use belong to no "
                f"village: {join_names(list(self.site_[alone]))}. "
                "Their flow is not counted, so a village can have "
                "more water than the table says."
            )
        flow = (
            self.villages_["flow"]
            if "flow" in self.villages_
            else pd.Series(np.nan, index=self.villages_.index)
        )
        empty = list(self.villages_["site"][flow.isna()])
        if empty:
            log.append(
                f"The flow of {len(empty)} village(s) is not known: "
                f"{join_names(empty)}. A point has no flow or no "
                "state, or no point was listed."
            )


def _soft_numbers(values: pd.Series) -> pd.Series:
    """Return numbers. A text stays for the checks when it is one."""
    return pd.to_numeric(values, errors="coerce")
