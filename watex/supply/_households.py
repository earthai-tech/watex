from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, Interval, validate_params
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io._table import read_table
from ..utils.validation import (
    check_option,
    find_columns,
    normalize_name,
)
from ._checks import plain
from ._table import join_names, read_villages

if TYPE_CHECKING:
    from matplotlib.axes import Axes

LADDER = (
    "safely managed",
    "basic",
    "limited",
    "unimproved",
    "surface water",
)
NOT_KNOWN = "not known"
ALL = "all the villages"
# A source that its construction protects, or not.
_IMPROVED = (
    "tap",
    "standpipe",
    "borehole",
    "protected well",
    "protected spring",
    "rainwater",
    "delivered water",
    "bottled water",
)
_SOURCES = {
    **dict.fromkeys(_IMPROVED, "improved"),
    "piped": "improved",
    "piped water": "improved",
    "tube well": "improved",
    "robinet": "improved",
    "borne fontaine": "improved",
    "forage": "improved",
    "pompe": "improved",
    "hand pump": "improved",
    "puits protege": "improved",
    "source protegee": "improved",
    "eau de pluie": "improved",
    "camion citerne": "improved",
    "eau en bouteille": "improved",
    "eau en sachet": "improved",
    "unprotected well": "unimproved",
    "unprotected spring": "unimproved",
    "puits non protege": "unimproved",
    "source non protegee": "unimproved",
    "surface water": "surface",
    "river": "surface",
    "lake": "surface",
    "pond": "surface",
    "eau de surface": "surface",
    "riviere": "surface",
    "marigot": "surface",
    "lac": "surface",
}
# Without "protected", nobody can tell.
_UNCLEAR = ("well", "spring", "puits", "source")
_YES = {
    "yes": 1.0,
    "oui": 1.0,
    "true": 1.0,
    "1": 1.0,
    "1.0": 1.0,
    "no": 0.0,
    "non": 0.0,
    "false": 0.0,
    "0": 0.0,
    "0.0": 0.0,
}
_ANSWERS = ("on_premises", "available", "safe")
# Largest value that a family can say.
_LARGEST = {
    "people": 100.0,
    "weight": np.inf,
    "volume": 20_000.0,
    "litres": 1000.0,
    "collection_time": 1440.0,
    "queue_time": 1440.0,
    "distance": 50_000.0,
}
_MEANS = ("litres", "collection_time", "queue_time", "distance")
_VILLAGE = ("village", "locality", "localité", "localite", "site")


@register(
    "supply.households",
    summary="From household interviews to numbers for each village",
    status="experimental",
    assumptions=(
        "The households of a village were chosen by chance, or their "
        "weights correct the choice."
    ),
)
@with_docs(SHARED_DOCS)
class HouseholdSurvey(BaseSurveyModel):
    """Turn the interviews of households into numbers for villages.

    A survey asks some families, not all, so each number has an
    interval. WATex gives the water for each person, the time to
    fetch it, and the part of the people on each step of the service
    ladder of WHO and UNICEF.

    Parameters
    ----------
    longest : float, default=30
        Time to go, wait and come back for a basic service (minutes).
    confidence : float, default=0.9
        Confidence of the intervals.
    min_households : int, default=10
        Fewer households than this give no number for a village.
    sources : dict, optional
        Your words for the sources of water, with ``"improved"``,
        ``"unimproved"`` or ``"surface"``, such as
        ``{"pozo protegido": "improved"}``.
    %(verbose)s

    Attributes
    ----------
    site_ : ndarray of str
        Name of each village.
    households_ : ndarray of int
        Number of interviews.
    basic_share_ : ndarray
        Part of the people with a basic service or better.
    villages_ : DataFrame
        One row for each village, ready for
        :class:`~watex.PriorityIndex`. A column such as
        ``litres_error`` has the standard error of ``litres``.
    intervals_ : DataFrame
        Each number of each village and of all of them, with its
        interval.
    ladder_ : DataFrame
        Part of the people on each step, from 0 to 1.
    data_ : DataFrame
        The answers, as WATex read them, with the ``step`` of each
        household. Names and telephone numbers are not kept.
    fit_log_ : list of str
        What WATex decided, and what is missing.

    Notes
    -----
    The numbers count people, not families: a household of eight
    counts twice as much as one of four. A water that is safely
    managed is improved, at home, available when needed and without
    contamination. WATex never supposes the last three: without
    their answers, the best step is ``"basic"``.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> answers = pd.DataFrame(
    ...     {
    ...         "village": ["A"] * 6,
    ...         "people": [4, 8, 5, 6, 3, 7],
    ...         "source": ["borehole"] * 5 + ["river"],
    ...         "collection_time": [10, 20, 45, 15, 25, 60],
    ...     }
    ... )
    >>> survey = wx.HouseholdSurvey(min_households=5).fit(answers)
    >>> round(float(survey.basic_share_[0]), 2)
    0.64
    """

    _kind = "Household survey"
    _results = {"site": "", "households": "", "basic_share": ""}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "longest": [Interval(Real, 0, None, closed="neither")],
        "confidence": FRACTION,
        "min_households": [Interval(Real, 2, None, closed="left")],
        "sources": [Mapping, None],
    }

    def __init__(
        self,
        *,
        longest: float = 30.0,
        confidence: float = 0.9,
        min_households: int = 10,
        sources: Mapping[str, str] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.longest = longest
        self.confidence = confidence
        self.min_households = min_households
        self.sources = sources
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        villages: SurveyLike | None = None,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> HouseholdSurvey:
        """Calculate the numbers of each village.

        Parameters
        ----------
        %(data_survey)s
            One row for each household: ``village``, and what was
            asked: ``people``, ``source``, ``collection_time`` and
            ``queue_time`` (minutes), ``distance`` (m), ``volume``
            (litres each day for the household) or ``litres`` (for
            one person), ``on_premises``, ``available`` and ``safe``
            (yes or no), and ``weight`` if the choice was not equal.
        villages : str, path-like or DataFrame, optional
            One row for each village: ``site``, ``population``, and
            ``households``, how many there are. They give the numbers
            of all the villages together, and narrower intervals where
            most households were visited.
        %(columns)s
        %(sheet)s

        Returns
        -------
        HouseholdSurvey
            The fitted object.
        """
        words = self._check_sources()
        table, log = read_table(data, sheet=sheet)
        frame = self._read(table, columns, log)
        frame["step"] = self._climb(frame, words, log)
        groups = None
        if villages is not None:
            groups, _ = read_villages(
                villages, ("population", "households")
            )
            groups = groups.set_index("site")
            away = [
                v
                for v in frame["site"].unique()
                if v not in groups.index
            ]
            if away:
                log.append(
                    f"{len(away)} village(s) of the interviews are "
                    f"not in the other table: {join_names(away)}."
                )
        self.data_ = frame
        rows = []
        for site, part in frame.groupby("site", sort=False):
            total = np.nan
            if groups is not None and "households" in groups:
                total = groups["households"].get(site, np.nan)
            rows += self._count(str(site), part, float(total))
        table = pd.DataFrame(rows)
        table = pd.concat(
            [table, self._join(table, frame, groups, log)],
            ignore_index=True,
        )
        self.intervals_ = table.drop(columns="freedom")
        self._arrange(frame, table, log)
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return one row for each village, to join with other data."""
        self._check_fitted()
        return self.villages_.copy()

    @validate_params(
        {
            "error": [Interval(Real, 0, 0.5, closed="neither")],
            "households": [
                Interval(Real, 1, None, closed="left"),
                None,
            ],
        }
    )
    def households_needed(
        self, error: float = 0.1, *, households: float | None = None
    ) -> int:
        """Return how many households to visit in one village.

        Parameters
        ----------
        error : float, default=0.1
            Half of the interval that you accept for a part of the
            people: 0.1 is 10 points of percent.
        households : float, optional
            Households of the village. A small village needs fewer.

        Returns
        -------
        int
            The number for the worst case, a part of one half, with
            the sizes and the weights of this survey.
        """
        from scipy.stats import norm

        self._check_fitted()
        z = norm.ppf(0.5 + self.confidence / 2)
        # Different weights make the interviews count for fewer.
        loss = [
            len(w) * (w**2).sum() / w.sum() ** 2
            for _, w in self.data_.groupby("site")["count"]
            if len(w) >= self.min_households
        ]
        needed = z**2 * 0.25 / error**2
        needed *= max(1.0, float(np.median(loss))) if loss else 1.0
        if households is not None:
            needed = needed / (1 + (needed - 1) / households)
        return int(np.ceil(needed - 1e-9))

    def plot(
        self, view: str = "ladder", *, ax: Axes | None = None
    ) -> Axes:
        """Draw the service ladder, or one number with its interval.

        Parameters
        ----------
        view : str, default="ladder"
            ``"ladder"``, or a number of ``intervals_``, such as
            ``"litres"`` or ``"collection_time"``.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_interval, plot_ladder

        self._check_fitted()
        names = [
            n
            for n in (*_MEANS, "basic_share")
            if n in set(self.intervals_["value"])
        ]
        check_option(view, ("ladder", *names), "view")
        if view == "ladder":
            return plot_ladder(self, ax)
        return plot_interval(self, view, ax)

    def _check_sources(self) -> dict[str, str]:
        given = dict(self.sources or {})
        for kind in given.values():
            check_option(
                kind, ("improved", "unimproved", "surface"), "sources"
            )
        return _SOURCES | {plain(w): k for w, k in given.items()}

    def _read(
        self,
        table: pd.DataFrame,
        columns: Mapping[str, str] | None,
        log: list[str],
    ) -> pd.DataFrame:
        given = dict(columns or {})
        place = next(
            (c for c, n in given.items() if n == "site"), None
        )
        for name in _VILLAGE:
            if place is None:
                place = next(
                    (c for c in table if normalize_name(c) == name),
                    None,
                )
        if place is None or place not in table:
            raise SurveyError(
                "The table needs the column 'village', the village of "
                "each household."
            )
        others = {
            "size": "people",
            "householdsize": "people",
            "taille": "people",
            "poids": "weight",
            "litresperday": "volume",
            "volumelitres": "volume",
            "mainsource": "source",
            "sourcedeau": "source",
        }
        rest = table.drop(columns=place)
        for column in rest:
            name = others.get(normalize_name(column))
            if name and name not in rest and column not in given:
                given[column] = name
        given.pop(place, None)
        found, said = find_columns(
            rest,
            [],
            [*_LARGEST, "source", *_ANSWERS],
            columns=given,
        )
        log += said
        if not set(found) - {"people", "weight"}:
            raise SurveyError(
                "The table has no answer that WATex knows, such as "
                "'collection_time', 'volume' or 'source'."
            )
        out = pd.DataFrame(index=table.index)
        out["site"] = table[place].astype("string").str.strip()
        lost = out["site"].isna()
        for name, largest in _LARGEST.items():
            if name not in found:
                continue
            given_ = rest[found[name]]
            values = pd.to_numeric(given_, errors="coerce")
            low = values <= 0 if name in _POSITIVE else values < 0
            bad = (
                (given_.notna() & values.isna())
                | low
                | (values > largest)
                | np.isinf(values)
            )
            if bad.any():
                log.append(
                    f"`{name}`: {int(bad.sum())} answer(s) are not "
                    "possible and were left out. The first one is "
                    f"{given_[bad].iloc[0]!r}, row "
                    f"{int(np.flatnonzero(bad)[0]) + 1}."
                )
            out[name] = values.mask(bad).astype(float)
        if "source" in found:
            out["source"] = rest[found["source"]].astype(object)
        for name in _ANSWERS:
            if name in found:
                words = rest[found[name]]
                out[name] = words.map(
                    lambda v: (
                        np.nan
                        if pd.isna(v)
                        else _YES.get(plain(v), np.nan)
                    )
                ).astype(float)
                bad = words.notna() & out[name].isna()
                if bad.any():
                    log.append(
                        f"`{name}`: {int(bad.sum())} answer(s) are "
                        "not yes or no."
                    )
        if lost.any():
            log.append(
                f"{int(lost.sum())} household(s) without a village "
                "were left out."
            )
            out = out[~lost]
        if out.empty:
            raise SurveyError("No household has a village.")
        out["site"] = out["site"].astype(object)
        return self._weigh(out.reset_index(drop=True), log)

    def _weigh(
        self, out: pd.DataFrame, log: list[str]
    ) -> pd.DataFrame:
        """Give each household the people that it stands for."""
        people = pd.Series(1.0, out.index)
        if "people" in out:
            middle = out.groupby("site")["people"].transform("median")
            unknown = out["people"].isna()
            people = out["people"].fillna(middle)
            people = people.fillna(out["people"].median()).fillna(1.0)
            if unknown.any():
                log.append(
                    f"{int(unknown.sum())} household(s) without a "
                    "size have the middle size of their village."
                )
        else:
            log.append(
                "The size of the households is not known, so each one "
                "counts the same."
            )
        weight = pd.Series(1.0, out.index)
        if "weight" in out:
            if out["weight"].isna().any():
                raise SurveyError(
                    "`weight` is empty for "
                    f"{int(out['weight'].isna().sum())} household(s)."
                )
            weight = out["weight"]
        out["count"] = people * weight
        if "litres" not in out and "volume" in out:
            if "people" not in out:
                raise SurveyError(
                    "`volume` needs `people`, to give the water of "
                    "one person."
                )
            out["litres"] = out["volume"] / out["people"]
        return out

    def _climb(
        self,
        frame: pd.DataFrame,
        words: dict[str, str],
        log: list[str],
    ) -> NDArray:
        """Return the step of the ladder of each household."""
        step = np.full(len(frame), NOT_KNOWN, dtype=object)
        if "source" not in frame:
            log.append(
                "The source of the water was not asked, so the "
                "service ladder is not known."
            )
            return step
        plain_words = frame["source"].map(
            lambda v: "" if pd.isna(v) else plain(v)
        )
        kind = plain_words.map(words).fillna("")
        unread = sorted(set(plain_words[(kind == "")]) - {""})
        if unread:
            unclear = [w for w in unread if w in _UNCLEAR]
            log.append(
                "These sources are not known: "
                f"{', '.join(unread[:6])}. "
                + (
                    "Say if a well or a spring is protected. "
                    if unclear
                    else ""
                )
                + "Name them with `sources`."
            )
        near = np.full(len(frame), np.nan)
        if "collection_time" in frame:
            times = frame["collection_time"].to_numpy()
            near = np.where(
                np.isnan(times), np.nan, times <= self.longest
            )
        home = _answer(frame, "on_premises")
        near = np.where(home == 1, 1.0, near)
        improved = (kind == "improved").to_numpy()
        step[(kind == "surface").to_numpy()] = "surface water"
        step[(kind == "unimproved").to_numpy()] = "unimproved"
        step[improved & (near == 0)] = "limited"
        step[improved & (near == 1)] = "basic"
        best = (
            improved
            & (home == 1)
            & (_answer(frame, "available") == 1)
            & (_answer(frame, "safe") == 1)
        )
        step[best] = "safely managed"
        return step

    def _count(
        self, site: str, part: pd.DataFrame, total: float
    ) -> list[dict[str, Any]]:
        """Return each number of one village."""
        weights = part["count"].to_numpy()
        rows = []
        numbers = {n: part[n].to_numpy() for n in _MEANS if n in part}
        known = (part["step"] != NOT_KNOWN).to_numpy()
        if known.any():
            for name, steps in {
                "basic_share": LADDER[:2],
                **{s: (s,) for s in LADDER},
            }.items():
                numbers[name] = np.where(
                    known, part["step"].isin(steps), np.nan
                )
        for name, values in numbers.items():
            has = np.isfinite(values)
            rows.append(
                {
                    "site": site,
                    "value": name,
                    "households": int(has.sum()),
                    **self._estimate(
                        values[has],
                        weights[has],
                        total,
                        share=name not in _MEANS,
                    ),
                }
            )
        return rows

    def _estimate(
        self,
        values: NDArray,
        weights: NDArray,
        total: float,
        *,
        share: bool,
    ) -> dict[str, float]:
        """Return a mean of the people, with its interval."""
        from scipy.stats import t

        n = len(values)
        empty = dict.fromkeys(
            ("mean", "error", "low", "high", "freedom"), np.nan
        )
        if n < self.min_households:
            return empty
        part = weights / weights.sum()
        mean = float(part @ values)
        # Each household was chosen, not each person.
        spread = n / (n - 1) * (part**2 @ (values - mean) ** 2)
        rest = max(1 - n / total, 0.0) if total >= n else 1.0
        error = float(np.sqrt(spread * rest))
        wide = t.ppf(0.5 + self.confidence / 2, n - 1)
        low, high = mean - wide * error, mean + wide * error
        if share:
            size = 1 / float(part @ part)
            low, high = _wilson(mean, size, wide * np.sqrt(rest))
        return {
            "mean": mean,
            "error": error,
            "low": max(low, 0.0),
            "high": high,
            "freedom": float(n - 1),
        }

    def _join(
        self,
        table: pd.DataFrame,
        frame: pd.DataFrame,
        groups: pd.DataFrame | None,
        log: list[str],
    ) -> pd.DataFrame:
        """Join the villages, by the people who live there."""
        from scipy.stats import norm

        if groups is None or "population" not in groups:
            log.append(
                "Give `villages` with their population to have the "
                "numbers of all of them together."
            )
            return table.iloc[:0]
        people = groups["population"]
        wide = norm.ppf(0.5 + self.confidence / 2)
        rows = []
        for name, part in table.groupby("value", sort=False):
            part = part.set_index("site")
            size = people.reindex(part.index)
            use = part["mean"].notna() & (size > 0)
            if not use.any():
                continue
            w = (size[use] / size[use].sum()).to_numpy()
            mean = float(w @ part["mean"][use])
            error = float(np.sqrt(w**2 @ part["error"][use] ** 2))
            high = mean + wide * error
            rows.append(
                {
                    "site": ALL,
                    "value": name,
                    "households": int(part["households"][use].sum()),
                    "mean": mean,
                    "error": error,
                    "low": max(mean - wide * error, 0.0),
                    "high": high if name in _MEANS else min(high, 1),
                    "freedom": np.inf,
                }
            )
        out = [
            s
            for s in people.index
            if s not in set(frame["site"]) and people[s] > 0
        ]
        if out:
            log.append(
                f"{len(out)} village(s) were not visited: "
                f"{join_names(out)}. {ALL.capitalize()} means those "
                "that were visited."
            )
        return pd.DataFrame(rows, columns=table.columns)

    def _arrange(
        self, frame: pd.DataFrame, table: pd.DataFrame, log: list[str]
    ) -> None:
        self.site_ = frame["site"].unique().astype(object)
        self.households_ = (
            frame.groupby("site").size()[self.site_].to_numpy()
        )
        wide = table.pivot(index="site", columns="value")
        places = [s for s in (*self.site_, ALL) if s in wide.index]
        steps = [s for s in LADDER if ("mean", s) in wide.columns]
        self.ladder_ = (
            wide["mean"].reindex(index=places, columns=steps)
        ).rename_axis(columns=None)
        out = pd.DataFrame(
            {"site": self.site_, "households_asked": self.households_}
        )
        for name in (*_MEANS, "basic_share"):
            if ("mean", name) not in wide.columns:
                continue
            for part, end in (("mean", ""), ("error", "_error")):
                out[name + end] = (
                    wide[(part, name)].reindex(self.site_).to_numpy()
                )
        self.villages_ = out
        self.basic_share_ = (
            out["basic_share"].to_numpy()
            if "basic_share" in out
            else np.full(len(out), np.nan)
        )
        few = self.households_ < self.min_households
        if few.any():
            log.append(
                f"{int(few.sum())} village(s) have fewer than "
                f"{self.min_households} interviews, so they have no "
                f"number: {join_names(list(self.site_[few]))}."
            )
        unsure = (frame["step"] == NOT_KNOWN).mean()
        if "source" in frame and unsure > 0.1:
            log.append(
                f"The step of {unsure:.0%} of the households is not "
                "known. The ladder counts only the others."
            )
        if "source" in frame and not set(_ANSWERS) <= set(frame):
            log.append(
                '"safely managed" needs the answers on_premises, '
                "available and safe."
            )


_POSITIVE = ("people", "weight")


def _answer(frame: pd.DataFrame, name: str) -> NDArray:
    if name in frame:
        return frame[name].to_numpy()
    return np.full(len(frame), np.nan)


def _wilson(
    share: float, size: float, wide: float
) -> tuple[float, float]:
    """Return the interval of a part, also near 0 and 1."""
    if wide == 0:
        return share, share
    square = wide**2 / size
    middle = (share + square / 2) / (1 + square)
    half = wide * np.sqrt(
        share * (1 - share) / size + square / (4 * size)
    )
    half /= 1 + square
    return max(middle - half, 0.0), min(middle + half, 1.0)
