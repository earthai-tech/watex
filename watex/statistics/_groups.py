from __future__ import annotations

from collections.abc import Mapping, Sequence
from itertools import combinations
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd

from ..api.docs import SHARED_DOCS
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    COUNT,
    FRACTION,
    POSITIVE,
    StrOptions,
    validate_params,
)
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io._table import read_table
from ..io._water import _ABSENT, _LESS
from ..utils.validation import (
    check_option,
    find_columns,
    normalize_name,
)
from . import _small
from ._neighbours import (
    distances,
    find_likeness,
    narrow,
    widen,
    widening,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

NO_DIFFERENCE = "no clear difference"
TOO_FEW = "too few samples"
HIDDEN = "all under the limit"
_PLACES = ("easting", "northing", "longitude", "latitude", "distance")
# Names of samples, even when they are numbers.
_NAMES = {"id", "site", "sample", "station", "echantillon"}
# Above this likeness, the log speaks of the neighbours.
_ALIKE = 0.2


class _Pair(NamedTuple):
    first: str
    second: str
    rows_first: NDArray
    rows_second: NDArray


@register(
    "statistics.groups",
    summary="Comparison of small groups, and what they can show",
    reference=Reference(
        authors=("Mann, H. B.", "Whitney, D. R."),
        year=1947,
        title=(
            "On a test of whether one of two random variables is "
            "stochastically larger than the other"
        ),
        journal="The Annals of Mathematical Statistics",
        volume="18",
        pages="50-60",
        doi="10.1214/aoms/1177730491",
    ),
    status="experimental",
    assumptions=(
        "The samples were chosen without looking at the result. The "
        "groups have a similar spread. One campaign shows one moment."
    ),
)
@with_docs(SHARED_DOCS)
class GroupComparison(BaseSurveyModel):
    """Compare rivers, aquifers or campaigns from a few samples.

    For each quantity of your table, WATex gives the size of the
    difference with its interval, and says whether the samples show
    it. It also says which differences are too small to be seen, and
    how many samples the next campaign needs.

    Parameters
    ----------
    group : str, default="group"
        Column that names the group of each sample, such as
        ``"river"``, ``"aquifer"`` or ``"season"``.
    paired_by : str, optional
        Column that names the station, when the same stations were
        sampled in each group, for example in two seasons. Each
        station is then compared with itself.
    scale : {"linear", "log"}, default="linear"
        ``"linear"`` gives a difference in the unit of the quantity.
        ``"log"`` gives a ratio, first group divided by second. The
        values must then be above zero. Without ``paired_by``, the
        p-values are the same.
    confidence : float, default=0.95
        Confidence of the intervals. A difference is shown when its
        corrected p-value is under ``1 - confidence``.
    correction : {"holm", "fdr"}, default="holm"
        With many quantities, some look different by chance.
        ``"holm"`` keeps the risk of a single false difference under
        ``1 - confidence``. ``"fdr"`` accepts that this part of the
        differences found is false, which suits a first search.
    %(verbose)s

    Attributes
    ----------
    group_ : ndarray of str
        Name of each group, in the order of the file.
    quantity_ : ndarray of str
        The quantities compared.
    table_ : DataFrame
        One row for each quantity and pair of groups: ``first`` and
        ``second``, their number of samples ``n_first`` and
        ``n_second``, their medians (NaN if half of the values are
        hidden), ``hidden``, the percent of values under a detection
        limit, ``difference`` with its interval ``low`` and ``high``,
        ``chance``, the chance that a sample of the first group is
        above one of the second, ``p_value``, ``p_corrected`` for the
        number of tests, ``detectable`` and ``result``.
        ``detectable`` is the smallest difference, in standard
        deviations, that these samples find 80 times out of 100.
    neighbours_ : DataFrame
        For each pair, how much close stations look alike (0 to 1),
        and the number of samples that the survey is worth.
    data_ : DataFrame
        The table, as WATex read it.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    The test uses the ranks of the values, and all the ways to share
    them out, so it needs no normal law (Mann and Whitney, 1947; with
    ``paired_by``, Wilcoxon, 1945). The difference is the middle of
    the differences between all the samples (Hodges and Lehmann,
    1963).

    A value such as ``"<0.02"`` is hidden. In the test, all the values
    under the highest detection limit are equal. In the interval, a
    hidden value can be anywhere between zero and its limit.

    If the file has coordinates, or a ``distance`` along each river,
    WATex measures how close stations look alike and widens the
    results. It removes most of the false differences, not all.

    ``low`` and ``high`` are not corrected for the number of
    quantities. They are infinite if the samples are too few.

    A quantity with all its values hidden is not a test, and is not
    counted.

    "No clear difference" never means that the groups are equal.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> survey = pd.DataFrame(
    ...     {
    ...         "river": ["A"] * 6 + ["B"] * 5,
    ...         "Cl": [34, 60, 52, 41, 75, 48, 310, 95, 280, 190, 240],
    ...         "pH": [6.8, 7, 6.5, 7, 6.9, 7.3, 6.7, 7.2, 6.6, 7, 7],
    ...     }
    ... )
    >>> study = wx.GroupComparison(group="river").fit(survey)
    >>> names = ["quantity", "difference", "low", "high", "result"]
    >>> study.table_[names]
      quantity  difference    low  high               result
    0       Cl      -190.0 -258.0 -47.0             B higher
    1       pH         0.0   -0.4   0.4  no clear difference
    """

    _kind = "Comparison of groups"
    _results = {"group": "", "quantity": ""}

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "group": [str],
        "paired_by": [str, None],
        "scale": [StrOptions(["linear", "log"])],
        "confidence": FRACTION,
        "correction": [StrOptions(["holm", "fdr"])],
    }

    def __init__(
        self,
        group: str = "group",
        *,
        paired_by: str | None = None,
        scale: str = "linear",
        confidence: float = 0.95,
        correction: str = "holm",
        verbose: int | bool | None = None,
    ) -> None:
        self.group = group
        self.paired_by = paired_by
        self.scale = scale
        self.confidence = confidence
        self.correction = correction
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        quantities: Sequence[str] | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> GroupComparison:
        """Compare the groups.

        Parameters
        ----------
        %(data_survey)s
            One row for each sample, with its group. The places are
            optional: ``easting`` and ``northing`` (m), ``longitude``
            and ``latitude``, or ``distance`` along each river.
        quantities : sequence of str, optional
            Columns to compare. All those with numbers by default.
            Choose them before you look at the values: each one more
            makes a difference harder to show.
        columns : dict, optional
            Your names of the places and the WATex names, for example
            ``{"pk": "distance"}``.
        %(sheet)s

        Returns
        -------
        GroupComparison
            The fitted object.
        """
        frame, log = read_table(data, sheet=sheet)
        self._read(frame, quantities, columns, log)
        pairs = self._make_pairs(log)
        self._likeness = [self._find_neighbours(p) for p in pairs]
        rows = [
            self._compare(name, pair, alike)
            for name in self.quantity_
            for pair, alike in zip(pairs, self._likeness, strict=True)
        ]
        table = pd.DataFrame(rows)
        self._tests = int(table["p_value"].notna().sum())
        self._judge(table)
        self.table_ = table
        self.neighbours_ = pd.DataFrame(
            {
                "first": [p.first for p in pairs],
                "second": [p.second for p in pairs],
                "likeness": [a[0] for a in self._likeness],
                "samples": [self._count(p) for p in pairs],
                "worth": [
                    self._count(p) / a[2]
                    for p, a in zip(pairs, self._likeness, strict=True)
                ],
            }
        )
        self._explain(pairs, log)
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return one row for each quantity and pair of groups."""
        self._check_fitted()
        return self.table_.copy()

    @validate_params(
        {
            "size": [*POSITIVE, "array-like"],
            "power": FRACTION,
            "n_tests": [*COUNT, None],
        }
    )
    def next_campaign(
        self,
        size: float | Sequence[float] = (0.5, 1.0, 1.5, 2.0),
        *,
        power: float = 0.8,
        n_tests: int | None = None,
    ) -> pd.DataFrame:
        """Return how many samples the next campaign needs.

        Parameters
        ----------
        size : float or sequence, default=(0.5, 1, 1.5, 2)
            Difference that you want to find, in standard deviations
            of a group. With ``paired_by``, in standard deviations of
            the change of the stations.
        power : float, default=0.8
            Chance to find it.
        n_tests : int, optional
            Number of quantities you will compare. By default, as many
            as in this survey. 1 is for one question chosen before.

        Returns
        -------
        DataFrame
            ``size``, ``samples`` in each group, or the number of
            stations with ``paired_by``, and ``chance_now``, the
            chance that this survey had to find it (the pair with the
            most samples).

        Notes
        -----
        The values are taken as normal, and the stations far enough
        from each other. Close stations need more samples.
        """
        self._check_fitted()
        tests = max(n_tests or self._tests, 1)
        alpha = (1 - self.confidence) / tests
        paired = self.paired_by is not None
        most = self.table_[["n_first", "n_second"]]
        n, m = most.loc[most.min(axis=1).idxmax()]
        rows = [
            {
                "size": float(one),
                "samples": _small.samples_needed(
                    one, alpha, power, paired=paired
                ),
                "chance_now": _small.chance_to_see(
                    one, int(n), int(m), alpha, paired=paired
                ),
            }
            for one in np.atleast_1d(np.asarray(size, dtype=float))
        ]
        return pd.DataFrame(rows)

    def plot(
        self,
        kind: str = "differences",
        *,
        quantity: str | None = None,
        groups: tuple[str, str] | None = None,
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the comparison.

        Parameters
        ----------
        kind : {"differences", "samples", "campaign"}
            ``"differences"`` draws the difference of each quantity
            with its interval, for one pair of groups. ``"samples"``
            draws all the values of one quantity. ``"campaign"`` draws
            the chance to find a difference with more samples.
        quantity : str, optional
            For ``"samples"``. The first one by default.
        groups : tuple of two str, optional
            For ``"differences"``. The first two by default.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._groups_plot import (
            plot_campaign,
            plot_differences,
            plot_samples,
        )

        self._check_fitted()
        check_option(
            kind, ["differences", "samples", "campaign"], "kind"
        )
        if kind == "campaign":
            return plot_campaign(self, ax)
        if kind == "samples":
            name = quantity or self.quantity_[0]
            check_option(name, list(self.quantity_), "quantity")
            return plot_samples(self, name, ax)
        table = self.table_
        first, second = groups or table.loc[0, ["first", "second"]]
        for name in (first, second):
            check_option(name, list(self.group_), "groups")
        part = table[
            (table["first"] == first) & (table["second"] == second)
        ]
        if part.empty:
            raise SurveyError(
                f"Give the groups in the order of the table: "
                f"({second!r}, {first!r})."
            )
        return plot_differences(self, part, ax)

    def _read(
        self,
        frame: pd.DataFrame,
        quantities: Sequence[str] | None,
        columns: Mapping[str, str] | None,
        log: list[str],
    ) -> None:
        group = _column_of(frame, self.group, "group")
        names = [group]
        if self.paired_by is not None:
            names.append(
                _column_of(frame, self.paired_by, "paired_by")
            )
        lost = frame[names].isna().any(axis=1)
        if lost.any():
            log.append(
                f"{int(lost.sum())} row(s) without a group or a "
                "station were left out."
            )
            frame = frame[~lost].reset_index(drop=True)
        self._groups = _to_names(frame[group])
        self._stations = (
            _to_names(frame[names[1]]) if len(names) > 1 else None
        )
        used = self._read_places(
            frame.drop(columns=names), columns, log
        )
        if quantities is None:
            wanted = [
                c
                for c in frame
                if c not in {*names, *used}
                and normalize_name(c) not in _NAMES
            ]
        else:
            wanted = list(quantities)
            for name in wanted:
                check_option(name, list(frame.columns), "quantities")
        values, limits, unread = {}, {}, []
        for name in wanted:
            read = _to_numbers(frame[name])
            if read is None or np.isnan(read[0]).all():
                unread.append(str(name))
                continue
            values[str(name)], limits[str(name)] = read
        if quantities is not None and unread:
            raise SurveyError(
                f"Not a column of numbers: {', '.join(unread)}."
            )
        if unread:
            log.append(
                "Columns without numbers were not compared: "
                f"{', '.join(unread)}."
            )
        if not values:
            raise SurveyError(
                "No column of numbers to compare was found."
            )
        self._values, self._limits = values, limits
        self.quantity_ = np.array(list(values), dtype=object)
        self.group_ = pd.unique(pd.Series(self._groups)).astype(object)
        if len(self.group_) < 2:
            raise SurveyError(
                f"Column {group!r} has one group only, "
                f"{self.group_[0]!r}. A comparison needs two."
            )
        if self.scale == "log":
            for name, given in values.items():
                if (given <= 0).any():
                    raise SurveyError(
                        f"{name!r} has values of zero or less, which "
                        "have no ratio. Use scale='linear', or leave "
                        "it out with `quantities`."
                    )
        out = pd.DataFrame({"group": self._groups})
        if self._stations is not None:
            out["station"] = self._stations
        self.data_ = out.assign(**values)

    def _read_places(
        self,
        frame: pd.DataFrame,
        columns: Mapping[str, str] | None,
        log: list[str],
    ) -> list[Any]:
        """Keep the distances. Return the columns that were used."""
        found, said = find_columns(frame, [], _PLACES, columns=columns)
        self._apart, self._across = None, False
        for pair in (
            ("easting", "northing"),
            ("longitude", "latitude"),
            ("distance",),
        ):
            if not set(pair) <= set(found):
                continue
            used = [found[n] for n in pair]
            read = [_to_numbers(frame[c]) for c in used]
            if any(r is None for r in read):
                continue
            log += [
                text
                for text in said
                if any(text.endswith(f"{n!r}.") for n in pair)
            ]
            places = np.column_stack([r[0] for r in read])
            self._apart = distances(
                places, degrees=pair[0] == "longitude"
            )
            # A distance along one river says nothing of another one.
            self._across = pair != ("distance",)
            # The other places are not a quantity either.
            return list(found.values())
        return []

    def _make_pairs(self, log: list[str]) -> list[_Pair]:
        rows = {
            g: np.flatnonzero(self._groups == g) for g in self.group_
        }
        pairs = []
        for first, second in combinations(self.group_, 2):
            a, b = rows[first], rows[second]
            if self._stations is not None:
                a, b = self._same_stations(first, second, a, b, log)
            pairs.append(_Pair(first, second, a, b))
        return pairs

    def _same_stations(self, first, second, a, b, log):
        places = []
        for group, part in ((first, a), (second, b)):
            names = pd.Index(self._stations[part])
            if names.has_duplicates:
                twice = names[names.duplicated()][0]
                raise SurveyError(
                    f"Station {twice!r} is there twice in group "
                    f"{group!r}. Keep one row for each station."
                )
            places.append(names)
        both = places[0].intersection(places[1], sort=False)
        if not len(both):
            raise SurveyError(
                f"Groups {first!r} and {second!r} have no station in "
                "common. Leave out `paired_by`."
            )
        alone = len(a) + len(b) - 2 * len(both)
        if alone:
            log.append(
                f"{alone} station(s) are in only one of {first!r} and "
                f"{second!r}, and were left out."
            )
        return (
            a[places[0].get_indexer(both)],
            b[places[1].get_indexer(both)],
        )

    def _find_neighbours(
        self, pair: _Pair
    ) -> tuple[float, float, float]:
        """Return the likeness, its distance and the widening."""
        if self._apart is None:
            return float("nan"), float("nan"), 1.0
        a, b = pair.rows_first, pair.rows_second
        if self.paired_by is not None:
            columns = [
                self._scaled(v[a]) - self._scaled(v[b])
                for v in self._values.values()
            ]
            rows, groups = a, np.zeros(len(a), dtype=int)
        else:
            rows = np.r_[a, b]
            columns = [v[rows] for v in self._values.values()]
            groups = np.repeat([0, 1], [len(a), len(b)])
        apart = self._apart[np.ix_(rows, rows)]
        likeness, usual = find_likeness(columns, groups, apart)
        blocks = []
        for g in np.unique(groups):
            known = (groups == g) & np.isfinite(apart.diagonal())
            if known.sum() > 1:
                blocks.append(apart[np.ix_(known, known)])
        return likeness, usual, widening(likeness, usual, blocks)

    def _scaled(self, values: NDArray) -> NDArray:
        return np.log(values) if self.scale == "log" else values

    def _count(self, pair: _Pair) -> int:
        n = len(pair.rows_first)
        paired = self.paired_by is not None
        return n if paired else n + len(pair.rows_second)

    def _compare(
        self, name: str, pair: _Pair, alike: tuple[float, ...]
    ) -> dict[str, Any]:
        paired = self.paired_by is not None
        values, limits = self._values[name], self._limits[name]
        a, b = values[pair.rows_first], values[pair.rows_second]
        la, lb = limits[pair.rows_first], limits[pair.rows_second]
        good_a, good_b = np.isfinite(a), np.isfinite(b)
        if paired:
            good_a = good_b = good_a & good_b
        a, la, b, lb = a[good_a], la[good_a], b[good_b], lb[good_b]
        n, m = len(a), len(b)
        hidden = np.r_[la, lb] > 0
        out: dict[str, Any] = {
            "quantity": name,
            "first": pair.first,
            "second": pair.second,
            "n_first": n,
            "n_second": m,
            "median_first": _median(a, la),
            "median_second": _median(b, lb),
            "hidden": 100 * hidden.mean() if len(hidden) else np.nan,
            "difference": np.nan,
            "low": np.nan,
            "high": np.nan,
            "chance": np.nan,
            "p_value": np.nan,
        }
        if min(n, m) < 2 or hidden.all():
            return out
        limit = max(la.max(), lb.max())
        # Nobody can sort the values under the highest limit.
        ra, rb = (np.where(v < limit, -np.inf, v) for v in (a, b))
        above, equal = ra[:, None] > rb, ra[:, None] == rb
        out["chance"] = float(np.mean(above + equal / 2))
        if paired:
            change = self._scaled(a) - self._scaled(b)
            change[(a < limit) & (b < limit)] = 0
            p_value = _small.compare_pairs(change)
        else:
            p_value = _small.compare_ranks(ra, rb)
        out["p_value"] = widen(p_value, alike[2])
        level = narrow(1 - self.confidence, alike[2])
        out |= self._interval(a, la, b, lb, level)
        return out

    def _interval(self, a, la, b, lb, level) -> dict[str, float]:
        """A hidden value is between zero and its limit."""
        paired = self.paired_by is not None

        def sort(first: NDArray, second: NDArray) -> NDArray:
            with np.errstate(divide="ignore"):
                return _small.all_differences(
                    self._scaled(first),
                    self._scaled(second),
                    paired=paired,
                )

        middle = float(np.median(sort(a, b)))
        out = _small.count_out(len(a), len(b), level, paired=paired)
        low, high = -np.inf, np.inf
        if out > 0:
            low_a, low_b = np.where(la, 0, a), np.where(lb, 0, b)
            top_a, top_b = np.where(la, la, a), np.where(lb, lb, b)
            low = float(sort(low_a, top_b)[out - 1])
            high = float(sort(top_a, low_b)[-out])
        found = np.array([middle, low, high])
        if self.scale == "log":
            found = np.exp(found)
        return dict(
            zip(("difference", "low", "high"), found, strict=True)
        )

    def _judge(self, table: pd.DataFrame) -> None:
        """Add the corrected p-values and the results."""
        alpha = 1 - self.confidence
        table["p_corrected"] = correct(
            table["p_value"].to_numpy(), self.correction
        )
        strict = alpha / max(self._tests, 1)
        paired = self.paired_by is not None
        seen, results = [], []
        for row in table.itertuples():
            n, m = row.n_first, row.n_second
            few = min(n, m) < 2
            seen.append(
                np.nan
                if few
                else _small.smallest_seen(
                    n, m, strict, 0.8, paired=paired
                )
            )
            needed = strict if self.correction == "holm" else alpha
            if row.p_corrected <= alpha:
                # In a tie of the medians, the ranks decide.
                up = row.chance > 0.5
                if paired:
                    neutral = 1.0 if self.scale == "log" else 0.0
                    up = row.difference > neutral
                results.append(
                    f"{row.first if up else row.second} higher"
                )
            elif row.hidden == 100:
                results.append(HIDDEN)
            elif few or _small.lowest_p(n, m, paired=paired) > needed:
                results.append(TOO_FEW)
            else:
                results.append(NO_DIFFERENCE)
        table["detectable"] = seen
        table["result"] = results

    def _explain(self, pairs: list[_Pair], log: list[str]) -> None:
        table = self.table_
        if self._tests > 1:
            log.append(
                f"{self._tests} comparisons were made, and the "
                "p-values are corrected for it."
            )
        few = table[table["result"] == TOO_FEW]
        if len(few):
            log.append(
                f"{len(few)} comparison(s) have too few samples to "
                f"show a difference among {self._tests}, whatever "
                "their values. Choose fewer quantities, or take more "
                "samples."
            )
        hidden = table.loc[table["hidden"] >= 50, "quantity"].unique()
        if len(hidden):
            log.append(
                "Half or more of the values are under a detection "
                f"limit for {', '.join(hidden)}. Ask for a more "
                "sensitive analysis."
            )
        if self._apart is None:
            log.append(
                "No places were given, so WATex cannot tell whether "
                "close stations look alike. If they do, the results "
                "are too sure."
            )
            return
        for pair, (likeness, _, factor) in zip(
            pairs, self._likeness, strict=True
        ):
            who = f"{pair.first!r} and {pair.second!r}"
            between = self._apart[
                np.ix_(pair.rows_first, pair.rows_second)
            ]
            if (
                self._across
                and self.paired_by is None
                and np.mean((between == 0).any(axis=1)) >= 0.5
            ):
                log.append(
                    f"Groups {who} have the same places. Name the "
                    "column of the stations with `paired_by`, to "
                    "compare each one with itself."
                )
            if np.isnan(likeness):
                log.append(
                    f"Too few stations in {who} to see whether close "
                    "ones look alike."
                )
            elif likeness > _ALIKE:
                n = self._count(pair)
                log.append(
                    f"Close stations look alike (likeness "
                    f"{likeness:.2f}): the {n} samples of {who} are "
                    f"worth about {max(round(n / factor), 1)}. The "
                    "results are wider for it, but stay a little too "
                    "sure."
                )


def _column_of(frame: pd.DataFrame, name: str, option: str) -> Any:
    """Return the column, whatever its capitals and accents."""
    if name in frame:
        return name
    for column in frame:
        if normalize_name(column) == normalize_name(name):
            return column
    raise SurveyError(
        f"Column {name!r} not found. Columns are: "
        f"{', '.join(map(str, frame.columns))}. Name it with "
        f"`{option}`."
    )


def _to_names(column: pd.Series) -> NDArray:
    names = column.astype(str).str.strip()
    return names.to_numpy(dtype=object)


def _to_numbers(column: pd.Series) -> tuple[NDArray, NDArray] | None:
    """Return the values and the detection limits, 0 if measured.

    None if a cell is a text. A hidden value is half of its limit.
    """
    values = np.full(len(column), np.nan)
    limits = np.zeros(len(column))
    for i, cell in enumerate(column):
        if cell is None or cell is pd.NA:
            continue
        if isinstance(cell, str):
            less = _LESS.fullmatch(cell)
            if less:
                limits[i] = float(less[1].replace(",", "."))
                values[i] = limits[i] / 2
                continue
            if cell.strip().lower() in {"", "nan", *_ABSENT}:
                continue
            cell = cell.strip().replace(",", ".")
        elif isinstance(cell, (bool, np.bool_)):
            return None
        try:
            values[i] = float(cell)
        except (TypeError, ValueError):
            return None
    values[np.isinf(values)] = np.nan
    return values, limits


def _median(values: NDArray, limits: NDArray) -> float:
    if not len(values) or np.mean(limits > 0) >= 0.5:
        return float("nan")
    return float(np.median(values))


def correct(p_values: NDArray, correction: str) -> NDArray:
    """Correct the p-values for their number. NaN are not counted."""
    out = np.full(len(p_values), np.nan)
    known = np.flatnonzero(np.isfinite(p_values))
    if not len(known):
        return out
    order = known[np.argsort(p_values[known], kind="stable")]
    sorted_p, count = p_values[order], len(order)
    rank = np.arange(count)
    if correction == "holm":
        found = np.maximum.accumulate(sorted_p * (count - rank))
    else:
        found = sorted_p * count / (rank + 1)
        found = np.minimum.accumulate(found[::-1])[::-1]
    out[order] = np.minimum(found, 1.0)
    return out
