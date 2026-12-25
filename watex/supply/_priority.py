from __future__ import annotations

from collections.abc import Mapping
from numbers import Real
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import (
    COUNT,
    SEED,
    SHARE,
    Interval,
    StrOptions,
    validate_params,
    whole_from,
)
from ..decorators import with_docs
from ..exceptions import SurveyError, ValidationError
from ._table import join_names, read_villages

if TYPE_CHECKING:
    from matplotlib.axes import Axes

# Value without any problem, and value of the worst problem. Where a
# standard exists, it is in the middle.
CRITERIA = {
    # Sphere: 500 m, 15 litres, 500 people for a hand pump. JMP of
    # WHO and UNICEF: 30 min to go, wait and come back.
    "distance": (0.0, 1000.0),
    "collection_time": (0.0, 60.0),
    "litres": (30.0, 0.0),
    "people_per_point": (0.0, 1000.0),
    # Choices of WATex.
    "queue_time": (0.0, 60.0),
    "outage_days": (0.0, 60.0),
    "dry_season": (1.0, 0.0),
    # Part of the people with a basic service, or better.
    "basic_share": (1.0, 0.0),
    # Results of WATex: a chance, and a value divided by its limit.
    "deficit_chance": (0.0, 1.0),
    "quality_ratio": (0.0, 2.0),
}
_PLACE = ("longitude", "latitude")


@register(
    "supply.priority",
    summary="Rank villages by several problems of water access",
    status="experimental",
    assumptions=(
        "The problems add up. The weights are a choice, not a "
        "measurement."
    ),
)
@with_docs(SHARED_DOCS)
class PriorityIndex(BaseSurveyModel):
    """Rank villages by how much they need an action for water.

    Each problem gets a mark from 0 (none) to 1 (the worst), and the
    marks are added with weights. Nobody knows the right weights, so
    WATex tries many of them, and says which ranks do not depend on
    this choice. A missing value can be anything: it widens the
    interval, and is never read as "no problem".

    Parameters
    ----------
    criteria : dict, optional
        For each column, the value without any problem and the value of
        the worst problem, such as ``{"cost": (0, 500)}``. They are
        added to those that WATex knows, or replace them.
    weights : dict, optional
        Importance of each column. All are equal by default.
    weight_doubt : float, default=0.5
        How wrong the weights can be: with 0.5, two thirds of those
        that are tried are between 0.6 and 1.6 times yours. 0 keeps
        yours.
    n_first : int, default=5
        Length of the list of the first villages, for
        ``first_chance_``.
    min_data : float, default=0.6
        Smallest part of the weights that must have a value, or the
        village has ``"not enough data"``.
    n_draws : int, default=4000
        Weights that are tried.
    random_state : int, default=0
        The same number gives the same result.
    %(verbose)s

    Attributes
    ----------
    site_ : ndarray of str
        Name of each village, in the order of the table.
    score_ : ndarray
        Priority, from 0 to 100: the middle of all the tries.
    data_share_ : ndarray
        Part of the weights that has a value, from 0 to 1.
    first_chance_ : ndarray
        Part of the tries where the village is in the first
        ``n_first``.
    ranking_ : DataFrame
        One row for each village, the highest score first, with the 90
        percent interval of the score and of the rank, the main
        problem, the status and the values to measure next.
    reasons_ : DataFrame
        Points that each problem adds to the score, with your weights.
        They say which action a village needs.
    marks_ : DataFrame
        Mark of each problem, from 0 to 1.
    data_ : DataFrame
        The values, as WATex read them.
    fit_log_ : list of str
        What WATex decided, and what is missing.

    Notes
    -----
    WATex knows these columns: ``distance`` to the water (m),
    ``queue_time`` and ``collection_time`` (minutes), ``litres`` for
    one person each day, ``people_per_point``, ``outage_days`` each
    year, ``dry_season`` (part of the flow that stays),
    ``deficit_chance`` of :class:`~watex.SupplyForecast`,
    ``basic_share`` of :class:`~watex.HouseholdSurvey`, and
    ``quality_ratio``, the worst value of the water divided by its
    limit. A mark of 0.5 is at the standard, where one exists: Sphere
    for the distance, the litres and the people, and 30 minutes for
    the collection (WHO and UNICEF).

    A column such as ``litres_error``, the standard error of
    ``litres``, makes the interval of the village wider.

    The index has to be tested with people who know the villages
    before it decides anything.

    Examples
    --------
    >>> import pandas as pd
    >>> import watex as wx
    >>> survey = pd.DataFrame(
    ...     {
    ...         "site": ["A", "B", "C"],
    ...         "distance": [100, 900, 400],
    ...         "queue_time": [10, 50, None],
    ...         "outage_days": [2, 40, 20],
    ...     }
    ... )
    >>> index = wx.PriorityIndex(n_first=1).fit(survey)
    >>> index.ranking_.index.tolist()
    ['B', 'C', 'A']
    >>> index.ranking_.loc["C", "measure_next"]
    'queue_time'
    """

    _kind = "Priority of the villages"
    _results = {
        "site": "",
        "score": "of 100",
        "first_chance": "",
        "data_share": "",
    }

    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "criteria": [Mapping, None],
        "weights": [Mapping, None],
        "weight_doubt": [Interval(Real, 0, 3, closed="both")],
        "n_first": COUNT,
        "min_data": SHARE,
        "n_draws": [whole_from(100)],
        "random_state": SEED,
    }

    def __init__(
        self,
        *,
        criteria: Mapping[str, tuple[float, float]] | None = None,
        weights: Mapping[str, float] | None = None,
        weight_doubt: float = 0.5,
        n_first: int = 5,
        min_data: float = 0.6,
        n_draws: int = 4000,
        random_state: Any = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.criteria = criteria
        self.weights = weights
        self.weight_doubt = weight_doubt
        self.n_first = n_first
        self.min_data = min_data
        self.n_draws = n_draws
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> PriorityIndex:
        """Mark the problems and rank the villages.

        Parameters
        ----------
        %(data_survey)s
            One row for each village, with the columns of the Notes or
            of ``criteria``. Leave a cell empty when the value is not
            known.
        %(columns)s
        %(sheet)s

        Returns
        -------
        PriorityIndex
            The fitted object.
        """
        criteria = self._check_options()
        frame, log = read_villages(
            data,
            (
                *criteria,
                *(p for p in _PLACE if p not in criteria),
                *(f"{n}_error" for n in criteria),
            ),
            columns=columns,
            sheet=sheet,
        )
        names = [n for n in criteria if n in frame]
        empty = [n for n in names if frame[n].isna().all()]
        names = [n for n in names if n not in empty]
        if len(names) < 2:
            raise SurveyError(
                "The table needs at least two columns to compare, "
                f"such as {', '.join(list(criteria)[:4])}. Add yours "
                "with `criteria`."
            )
        if empty:
            log.append(
                f"Columns without any value: {', '.join(empty)}."
            )
        absent = [n for n in self.criteria or {} if n not in frame]
        absent += [n for n in self.weights or {} if n not in names]
        if absent:
            raise SurveyError(
                f"The table has no value for {absent[0]!r}, which is "
                "in `criteria` or `weights`."
            )

        marks = pd.DataFrame(index=frame["site"])
        for name in names:
            best, worst = criteria[name]
            part = (frame[name].to_numpy() - best) / (worst - best)
            marks[name] = np.clip(part, 0, 1)
        given = np.array(
            [(self.weights or {}).get(n, 1.0) for n in names]
        )
        _warn_doubles(marks, log)
        known = marks.notna().to_numpy()
        weights = given / given.sum()
        self.data_ = frame
        self.marks_ = marks
        self.site_ = frame["site"].to_numpy(dtype=object)
        self.data_share_ = known @ weights
        self.reasons_ = 100 * marks * weights + 0.0
        top = self.reasons_.fillna(-1).to_numpy()
        main = np.array(names, dtype=object)[top.argmax(axis=1)]
        main[top.max(axis=1) <= 0] = ""

        random = check_random_state(self.random_state)
        shape = (self.n_draws, len(names))
        tried = given * np.exp(
            self.weight_doubt * random.normal(size=shape)
        )
        tried /= tried.sum(axis=1, keepdims=True)
        scores = tried @ np.nan_to_num(marks.to_numpy()).T
        self._add_errors(scores, tried, criteria, random)
        for i in np.flatnonzero(~known.all(axis=1)):
            # An unknown problem can be absent, or the worst.
            missing = ~known[i]
            guess = random.uniform(size=(self.n_draws, missing.sum()))
            scores[:, i] += (tried[:, missing] * guess).sum(axis=1)
        scores *= 100
        low, middle, high = np.quantile(
            scores, [0.05, 0.5, 0.95], axis=0
        )
        self.score_ = middle
        order = np.argsort(-scores, axis=1, kind="stable")
        ranks = np.argsort(order, axis=1, kind="stable") + 1
        rank_low, rank_high = np.quantile(
            ranks, [0.05, 0.95], axis=0, method="nearest"
        )
        first = order[:, : self.n_first]
        self.first_chance_ = (
            np.bincount(first.ravel(), minlength=len(frame))
            / self.n_draws
        )
        enough = self.data_share_ >= self.min_data - 1e-9
        by_weight = np.argsort(-weights, kind="stable")
        table = pd.DataFrame(
            {
                "score": middle,
                "low": low,
                "high": high,
                "first_chance": self.first_chance_,
                "rank_low": rank_low.astype(int),
                "rank_high": rank_high.astype(int),
                "main_problem": main,
                "data_share": self.data_share_,
                "status": np.where(
                    enough, "ranked", "not enough data"
                ),
                "measure_next": [
                    ", ".join(names[j] for j in by_weight if not k[j])
                    for k in known
                ],
            },
            index=pd.Index(self.site_, name="site"),
        )
        self.ranking_ = table.sort_values(
            "score", ascending=False, kind="stable"
        )
        if not enough.all():
            log.append(
                f"{int((~enough).sum())} village(s) do not have "
                "enough data to be ranked: "
                f"{join_names(list(self.site_[~enough]))}. This does "
                "not mean that they have no problem."
            )
        if self.weights is None:
            log.append(
                "All the columns have the same weight. Choose the "
                "weights with the people who will use the result."
            )
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return the ranking, with the site as a column."""
        self._check_fitted()
        return self.ranking_.reset_index()

    @validate_params(
        {
            "n_sites": COUNT,
            "view": [StrOptions(["ranking", "map", "reasons"])],
        }
    )
    def plot(
        self,
        n_sites: int = 20,
        *,
        view: str = "ranking",
        ax: Axes | None = None,
    ) -> Axes:
        """Draw the score of the villages, its reasons or a map.

        Parameters
        ----------
        n_sites : int, default=20
            How many villages to draw. The map has them all.
        view : {"ranking", "map", "reasons"}, default="ranking"
            ``"ranking"`` shows the scores with their interval.
            ``"reasons"`` shows what each problem adds. ``"map"``
            needs ``longitude`` and ``latitude`` in the table.
        ax : matplotlib Axes, optional
            Axes to draw on. New ones are created by default.

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import (
            plot_priority,
            plot_priority_map,
            plot_reasons,
        )

        self._check_fitted()
        if view == "reasons":
            return plot_reasons(self, n_sites, ax)
        if view == "map":
            places = self.data_.reindex(columns=_PLACE)
            if not places.notna().all(axis=1).any():
                raise ValidationError(
                    "The map needs the columns 'longitude' and "
                    "'latitude' in the table of the villages."
                )
            return plot_priority_map(self, ax)
        return plot_priority(self, n_sites, ax)

    def _add_errors(
        self,
        scores: NDArray,
        tried: NDArray,
        criteria: Mapping[str, tuple[float, float]],
        random: Any,
    ) -> None:
        """Move the scores as the errors of the values allow."""
        for j, name in enumerate(self.marks_):
            if f"{name}_error" not in self.data_:
                continue
            error = self.data_[f"{name}_error"].fillna(0).to_numpy()
            if (error < 0).any():
                raise SurveyError(f"`{name}_error` must be 0 or more.")
            best, worst = criteria[name]
            values = self.data_[name].to_numpy()
            other = values + error * random.normal(size=scores.shape)
            mark = np.clip((other - best) / (worst - best), 0, 1)
            change = mark - self.marks_[name].to_numpy()
            scores += tried[:, [j]] * np.nan_to_num(change)

    def _check_options(self) -> dict[str, tuple[float, float]]:
        out = {**CRITERIA, **(self.criteria or {})}
        for name, ends in out.items():
            if (
                np.shape(ends) != (2,)
                or not np.isfinite(ends).all()
                or ends[0] == ends[1]
            ):
                raise ValidationError(
                    f"The criterion {name!r} needs two different "
                    "values, without any problem and with the worst "
                    f"one, got {ends!r}."
                )
        for name, value in (self.weights or {}).items():
            if not 0 < value < np.inf:
                raise ValidationError(
                    f"The weight of {name!r} must be more than 0, got "
                    f"{value!r}."
                )
        return out


def _warn_doubles(marks: pd.DataFrame, log: list[str]) -> None:
    """Say which columns tell the same problem two times."""
    table = marks.corr(method="spearman", min_periods=8)
    for i, one in enumerate(table):
        for other in list(table)[i + 1 :]:
            if table.loc[one, other] > 0.9:
                log.append(
                    f"`{one}` and `{other}` rank the villages almost "
                    "in the same way, so this problem counts twice. "
                    "Lower their weights, or keep one."
                )
