from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from scipy.stats import binom

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..base import BaseSurveyModel
from ..compat.sklearn import DURATION, FRACTION
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..io import read_plant
from ._dose import read_doses

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: Tests of the last period, and a chance too small to be luck.
_LAST, _LUCK = 20, 0.01


@register(
    "treatment.advice_review",
    summary="Advised doses against the operator and the jar tests",
    status="experimental",
    assumptions=(
        "The jar tests tell the best dose. Each one is compared with "
        "the advice and the applied dose just before it."
    ),
)
@with_docs(SHARED_DOCS)
class AdviceReview(BaseSurveyModel):
    """Compare the advised doses with what the operator did.

    Run the advice beside the operator for some weeks, without
    following it. The jar tests then say who was closer to the best
    dose. The review also sees when the advice gets old.

    Parameters
    ----------
    coverage : float, default=0.9
        Coverage asked from :class:`DoseAdvisor`.
    within : str, default="3h"
        Longest time between a dose and the row it is compared with.
        For one value a day, use ``"1D"``.
    %(verbose)s

    Attributes
    ----------
    table_ : DataFrame
        One row for each advice: ``date``, ``dose``, ``low``,
        ``high``, ``applied`` and ``change``, the advice against the
        applied dose in percent.
    tests_ : DataFrame
        One row for each jar test: ``best``, ``advised``,
        ``applied`` and ``inside``.
    comparison_ : DataFrame
        For the advice and the operator, on the same jar tests:
        usual ``error`` (percent), ``bias`` (percent), and part of
        the doses ``too_low`` by more than 15 percent.
    advised_ : float
        Part of the time with an advice.
    covered_ : float
        Part of the jar tests inside the range of the advice.
    product_ : float
        Product that the advice would have used, against the applied
        one (percent). Negative is less.
    aging_ : bool
        True when the last 20 tests left the range too often to be
        luck.

    Notes
    -----
    Less product is good only if the water stays clear. Read
    ``product_`` together with ``too_low``. Before some jar tests are
    done, nobody knows if the advice or the operator was right.

    Examples
    --------
    >>> import watex as wx
    >>> plant = wx.simulate_plant(365, faults=False)
    >>> first = plant.jars["date"] < "2026-11-01"
    >>> advisor = wx.DoseAdvisor(features=["ph"])
    >>> advisor = advisor.fit(plant.jars[first])
    >>> later = plant.records[plant.records["date"] >= "2026-11-01"]
    >>> review = wx.AdviceReview().fit(
    ...     advisor.advise(later), later, plant.jars[~first]
    ... )
    >>> list(review.comparison_.index)
    ['advice', 'operator']
    """

    _kind = "Review of the advice"
    _results = {
        "advised": "",
        "covered": "",
        "product": "%",
        "aging": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "coverage": FRACTION,
        "within": DURATION,
    }

    def __init__(
        self,
        *,
        coverage: float = 0.9,
        within: str = "3h",
        verbose: int | bool | None = None,
    ) -> None:
        self.coverage = coverage
        self.within = within
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        advice: pd.DataFrame,
        records: Any,
        jars: Any = None,
        *,
        goal: float = 5.0,
        columns: Mapping[str, str] | None = None,
    ) -> AdviceReview:
        """Compare the doses.

        Parameters
        ----------
        advice : DataFrame
            The table of :meth:`DoseAdvisor.advise`, with its dates.
        records : DataFrame or path
            The records of the plant, with the ``dose`` applied, and
            the ``flow`` if you have it.
        jars : JarTest, DataFrame or path, optional
            Jar tests of the same period, that the advisor did not
            know.
        goal : float, default=5.0
            Goal of the jar tests (NTU), if they are not yet fitted.
        %(columns)s
            For ``records``.

        Returns
        -------
        AdviceReview
            The fitted object.
        """
        log: list[str] = []
        lost = [
            n
            for n in ("date", "dose", "low", "high")
            if n not in advice
        ]
        if lost:
            raise ValidationError(
                f"The advice has no {', '.join(lost)}. Give `advise` "
                "a table with a column `date`."
            )
        plant = read_plant(records, columns=columns)
        if "dose" not in plant:
            raise ValidationError(
                "The records have no applied dose. Name it `dose`, or "
                "use `columns`."
            )
        names = [n for n in ("date", "dose", "flow") if n in plant]
        applied = plant[names].rename(columns={"dose": "applied"})
        left = advice[["date", "dose", "low", "high"]].copy()
        left["date"] = pd.to_datetime(left["date"])
        table = self._join(
            left.sort_values("date"), applied.dropna(subset="applied")
        )
        self.advised_ = float(left["dose"].notna().mean())
        table["change"] = 100 * (table["dose"] / table["applied"] - 1)
        self.table_ = table.reset_index(drop=True)
        both = table[["dose", "applied"]].notna().all(axis=1)
        if not both.any():
            raise ValidationError(
                "No advice has an applied dose close in time. Look at "
                f"the dates, or at `within`, now {self.within!r}."
            )
        size = table["flow"] if "flow" in table else 1.0
        if "flow" not in table:
            log.append(
                "The records have no flow, so each row counts the "
                "same in `product_`."
            )
        used = (table[["dose", "applied"]].mul(size, axis=0))[both]
        total = used.sum()
        self.product_ = float(
            100 * (total["dose"] / total["applied"] - 1)
        )
        self._compare(jars, goal, applied, left, log)
        return self._finish(log)

    def to_frame(self) -> pd.DataFrame:
        """Return a copy of ``table_``.

        Returns
        -------
        DataFrame
            One row for each advice.
        """
        self._check_fitted()
        return self.table_.copy()

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the advice, the operator and the jar tests in time.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_review

        self._check_fitted()
        return plot_review(self, ax)

    def _join(
        self, left: pd.DataFrame, right: pd.DataFrame, way="nearest"
    ) -> pd.DataFrame:
        unit = "datetime64[ns]"
        return pd.merge_asof(
            left.astype({"date": unit}),
            right.astype({"date": unit}).sort_values("date"),
            on="date",
            direction=way,
            tolerance=pd.Timedelta(self.within),
        )

    def _compare(
        self,
        jars: Any,
        goal: float,
        applied: pd.DataFrame,
        advice: pd.DataFrame,
        log: list[str],
    ) -> None:
        names = ["error", "bias", "too_low"]
        self.comparison_ = pd.DataFrame(columns=names, dtype=float)
        self.tests_ = pd.DataFrame(
            columns=["date", "best", "advised", "applied", "inside"]
        )
        self.covered_, self.aging_ = np.nan, False
        if jars is None:
            log.append(
                "Without jar tests, nobody knows if the advice or the "
                "operator was right. Give them with `jars`."
            )
            return
        tests = read_doses(jars, goal, None, log)
        if "date" not in tests:
            raise ValidationError("The jar tests have no date.")
        best = tests[["date", "dose"]].sort_values("date")
        best = best.rename(columns={"dose": "best"})
        given = advice.rename(columns={"dose": "advised"})
        # Before the test: after it, the operator knows its result.
        doses = applied[["date", "applied"]].dropna()
        doses = doses.assign(date=doses["date"] + pd.Timedelta("1s"))
        table = self._join(best, given)
        table = self._join(table, doses, "backward")
        table = table.dropna(subset=["advised", "applied"])
        inside = table["best"].between(table["low"], table["high"])
        table["inside"] = inside
        self.tests_ = table.reset_index(drop=True)
        if table.empty:
            log.append(
                "No jar test has an advice and an applied dose close "
                "in time."
            )
            return
        rows = {}
        for name, column in (
            ("advice", "advised"),
            ("operator", "applied"),
        ):
            gap = table[column] / table["best"] - 1
            rows[name] = {
                "error": 100 * gap.abs().median(),
                "bias": 100 * gap.median(),
                "too_low": (gap < -0.15).mean(),
            }
        self.comparison_ = pd.DataFrame.from_dict(rows, orient="index")
        self.covered_ = float(inside.mean())
        last = inside[-_LAST:]
        luck = binom.cdf(last.sum(), len(last), self.coverage)
        self.aging_ = bool(luck < _LUCK)
        if self.aging_:
            log.append(
                f"Only {last.sum()} of the last {len(last)} jar tests "
                "are in the range of the advice. Give them to "
                "`DoseAdvisor.update`, and look at the sensors."
            )
        if len(table) < _LAST:
            log.append(
                f"{len(table)} jar test(s) are few to judge. Wait for "
                f"{_LAST}."
            )
