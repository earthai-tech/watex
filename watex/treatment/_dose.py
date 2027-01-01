from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import ArrayLike, NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import FRACTION, POSITIVE, StrOptions
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..io import read_jar_tests, read_plant
from ..io._plant import RAW
from ._jars import JarTest

if TYPE_CHECKING:
    from matplotlib.axes import Axes

#: Fewest jar tests for a curve, and for an advice with its range.
_CURVE, _ADVICE = 5, 20
#: Outside the known waters by more than this, a jar test is needed.
_BEYOND = 0.1
#: Errors kept for the range: the most recent ones.
_RECENT = 60
#: Models fitted at most to measure the errors forward in time.
_REFITS = 40
_ADVISED, _ASK = "advised", "jar test needed"

_DOCS = {
    **SHARED_DOCS,
    "goal": """
        goal : float, default=5.0
            Highest turbidity accepted in the settled water (NTU). It
            is used only when ``fit`` receives the jars, and not a
            fitted :class:`JarTest`.
        """,
    "tests": """
        data : JarTest, DataFrame or path
            A fitted :class:`JarTest`, the jars themselves, or one row
            for each test with ``turbidity`` (NTU) and ``dose``
            (mg/L), as :meth:`JarTest.to_frame` gives.
        """,
}


@register(
    "treatment.dose_curve",
    summary="Dose of coagulant from the raw turbidity",
    status="experimental",
    assumptions=(
        "The dose follows a power of the turbidity: "
        "dose = a * turbidity ** b."
    ),
)
@with_docs(_DOCS)
class DoseCurve(BaseSurveyModel):
    """Draw the dose of coagulant against the raw turbidity.

    The simplest rule of a plant, ``dose = a * turbidity ** b``,
    learned from its jar tests. It needs only the turbidity, and it
    can be printed and put on the wall.

    Parameters
    ----------
    %(goal)s
    %(verbose)s

    Attributes
    ----------
    a_, b_ : float
        The two numbers of the curve. ``b_`` is often between 0.3 and
        0.7: ten times more mud does not need ten times more product.
    error_ : float
        Usual error (median) of the curve at the known tests, in
        percent of the dose.
    turbidity_range_ : tuple of float
        Lowest and highest turbidity of the tests (NTU). Do not use
        the curve outside.
    data_ : DataFrame
        The tests used.

    See Also
    --------
    DoseAdvisor : Uses the other sensors too, and gives a range.

    Examples
    --------
    >>> import watex as wx
    >>> jars = wx.JarTest().fit(wx.simulate_plant().jars)
    >>> curve = wx.DoseCurve().fit(jars)
    >>> round(curve.b_, 2)
    0.49
    >>> curve.predict([20, 200]).round()
    array([10., 31.])
    """

    _kind = "Dose curve"
    _results = {
        "a": "",
        "b": "",
        "error": "%",
        "turbidity_range": "NTU",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "goal": POSITIVE,
    }

    def __init__(
        self, goal: float = 5.0, *, verbose: int | bool | None = None
    ) -> None:
        self.goal = goal
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self,
        data: Any,
        *,
        columns: Mapping[str, str] | None = None,
    ) -> DoseCurve:
        """Learn the curve from jar tests.

        Parameters
        ----------
        %(tests)s
        %(columns)s

        Returns
        -------
        DoseCurve
            The fitted object.
        """
        log: list[str] = []
        table = read_doses(data, self.goal, columns, log)
        _enough(table, _CURVE)
        x = np.log(table["turbidity"].to_numpy(float))
        y = np.log(table["dose"].to_numpy(float))
        if np.ptp(x) < np.log(1.5):
            raise ValidationError(
                "All the tests have about the same turbidity, so they "
                "cannot give a curve. Add tests of clearer and "
                "muddier water."
            )
        model = _Linear(0).fit(x[:, None], y)
        self.a_ = float(np.exp(model.predict(np.zeros((1, 1)))[0]))
        self.b_ = float(model.slopes[0])
        gap = np.exp(model.predict(x[:, None]) - y) - 1
        self.error_ = float(100 * np.median(np.abs(gap)))
        seen = np.exp(x)
        self.turbidity_range_ = (float(seen.min()), float(seen.max()))
        self.data_ = table
        _tell_slope(self.b_, log)
        return self._finish(log)

    def predict(self, turbidity: ArrayLike) -> NDArray:
        """Return the dose of each raw turbidity.

        Parameters
        ----------
        turbidity : float or array-like
            Turbidity of the raw water (NTU). Keep it inside
            ``turbidity_range_``.

        Returns
        -------
        ndarray or float
            Dose of coagulant (mg/L).
        """
        self._check_fitted()
        water = np.asarray(turbidity, dtype=float)
        # Missing stays missing, and clear water has no logarithm.
        return self.a_ * np.maximum(water, 0.1) ** self.b_

    @with_docs(_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the tests and the curve.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_curve

        self._check_fitted()
        return plot_curve(self, ax)


@register(
    "treatment.dose_advisor",
    summary="Dose of coagulant with its range, or a refusal",
    status="experimental",
    assumptions=(
        "The next waters are like those of the jar tests. The range "
        "comes from errors measured forward in time, so its coverage "
        "is close to the target, not guaranteed."
    ),
)
@with_docs(_DOCS)
class DoseAdvisor(BaseSurveyModel):
    """Advise a dose of coagulant, with its range.

    It learns from the jar tests of a plant. The turbidity gives the
    dose along a curve, and the other sensors correct it. When the
    water is not like the known ones, it gives no dose and asks for a
    jar test.

    Parameters
    ----------
    %(goal)s
    coverage : float, default=0.9
        Part of the jar tests whose best dose must be in the range.
    correction : {"linear", "trees", "none"}, default="linear"
        How the other sensors correct the curve: in proportion, with
        boosted trees, or not at all.
    features : list of str, optional
        Quantities of the raw water to use, such as ``["ph"]``, with
        the turbidity. By default, all those that most tests have.
    limits : tuple of float, optional
        Lowest and highest dose that the plant can give (mg/L). A dose
        outside is not advised.
    %(verbose)s

    Attributes
    ----------
    features_ : list of str
        Quantities used.
    effects_ : Series
        Change of the dose (percent) when a quantity rises by its
        usual variation, the others being the same. Empty with
        ``correction="trees"``.
    tested_ : DataFrame
        Tests advised by a model that knew only the earlier ones:
        ``date``, ``turbidity``, ``best``, ``dose``, ``low``, ``high``
        and ``inside``.
    comparison_ : DataFrame
        Usual error (percent), bias (percent) and part of the doses
        too low by more than 15 percent, on these same tests, for the
        advisor, the curve alone and the dose of the last jar test.
    error_ : float
        Usual error of the advisor (percent).
    covered_ : float
        Part of these tests whose best dose was in the range.
    data_ : DataFrame
        The tests used.

    See Also
    --------
    JarTest : Finds the best dose of each test.
    SensorCheck : Removes the wrong values of the sensors first.
    watex.validate_in_time : The same check for any model.

    Notes
    -----
    The advice is for the operator, who decides. Keep doing jar tests:
    one each week, and one in each flood, and give them to
    :meth:`update`.

    The tests must have a date, or be in the order of time.

    Examples
    --------
    >>> import watex as wx
    >>> jars = wx.JarTest().fit(wx.simulate_plant().jars)
    >>> advisor = wx.DoseAdvisor(features=["ph"]).fit(jars)
    >>> water = {"turbidity": [40, 5000], "ph": [6.9, 6.9]}
    >>> advice = advisor.advise(water)
    >>> list(advice["decision"])
    ['advised', 'jar test needed']
    """

    _kind = "Dose advisor"
    _reader = staticmethod(read_jar_tests)
    _results = {
        "features": "",
        "effects": "%",
        "error": "%",
        "covered": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "goal": POSITIVE,
        "coverage": FRACTION,
        "correction": [StrOptions({"linear", "trees", "none"})],
        "features": "no_validation",
        "limits": "no_validation",
    }

    def __init__(
        self,
        goal: float = 5.0,
        *,
        coverage: float = 0.9,
        correction: str = "linear",
        features: Sequence[str] | None = None,
        limits: tuple[float, float] | None = None,
        verbose: int | bool | None = None,
    ) -> None:
        self.goal = goal
        self.coverage = coverage
        self.correction = correction
        self.features = features
        self.limits = limits
        self.verbose = verbose

    @with_docs(_DOCS)
    def fit(
        self,
        data: Any,
        *,
        columns: Mapping[str, str] | None = None,
    ) -> DoseAdvisor:
        """Learn from jar tests, and measure the errors.

        Parameters
        ----------
        %(tests)s
        %(columns)s

        Returns
        -------
        DoseAdvisor
            The fitted object.
        """
        log: list[str] = []
        self._check_limits()
        table = read_doses(data, self.goal, columns, log)
        return self._learn(table, log)

    @with_docs(_DOCS)
    def update(
        self,
        data: Any,
        *,
        columns: Mapping[str, str] | None = None,
    ) -> DoseAdvisor:
        """Add new jar tests to the known ones.

        The range is learned again too. It gets wider when the advice
        was wrong, and narrower when it was right.

        Parameters
        ----------
        %(tests)s
        %(columns)s

        Returns
        -------
        DoseAdvisor
            The same object, fitted on all the tests.
        """
        self._check_fitted()
        log: list[str] = []
        new = read_doses(data, self.goal, columns, log)
        if ("date" in new) != ("date" in self.data_):
            raise ValidationError(
                "The known tests and the new ones must both have a "
                "date, or both have none."
            )
        table = pd.concat([self.data_, new], ignore_index=True)
        # The same file with some more tests is a usual case.
        keys = [n for n in ("date", "turbidity", "dose") if n in new]
        if "date" in new:
            table = table.drop_duplicates(keys, ignore_index=True)
        return self._learn(table, log)

    def advise(self, water: Any) -> pd.DataFrame:
        """Advise a dose for each water.

        Parameters
        ----------
        water : DataFrame, mapping or path
            The quantities of ``features_``, such as the ``clean_``
            table of :class:`SensorCheck`, or a file that
            :func:`~watex.io.read_plant` reads.

        Returns
        -------
        DataFrame
            ``dose``, ``low`` and ``high`` (mg/L), ``decision``
            (``"advised"`` or ``"jar test needed"``) and ``reason``.
            The dose is missing when it is not advised.
        """
        self._check_fitted()
        table = _to_table(water)
        missing = [n for n in self.features_ if n not in table]
        if missing:
            raise ValidationError(
                f"The water has no {', '.join(missing)}. Give these "
                "columns, or choose others with `features`."
            )
        X = _levels(table, self.features_)
        reason = self._refuse(X)
        known = np.isfinite(X).all(axis=1)
        level = np.full(len(X), np.nan)
        if known.any():
            level[known] = self._model.predict(X[known])
        dose = np.exp(level)
        if self.limits is not None:
            low, high = self.limits
            for wrong, text in (
                (dose < low, "below what the plant can give"),
                (dose > high, "above what the plant can give"),
            ):
                reason[wrong & (reason == "")] = f"The dose is {text}"
        good = reason == ""
        width = np.exp(self._half)
        out = pd.DataFrame(
            {
                "dose": np.where(good, dose, np.nan),
                "low": np.where(good, dose / width, np.nan),
                "high": np.where(good, dose * width, np.nan),
                "decision": np.where(good, _ADVISED, _ASK),
                "reason": reason,
            },
            index=table.index,
        )
        if "date" in table:
            out.insert(0, "date", table["date"])
        return out

    @with_docs(_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the advice against the best dose of the jar tests.

        Each dose was advised before its test was known.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_advice

        self._check_fitted()
        return plot_advice(self, ax)

    def _check_limits(self) -> None:
        if self.limits is None:
            return
        try:
            low, high = (float(v) for v in self.limits)
        except (TypeError, ValueError):
            low, high = 1.0, 0.0
        if not 0 <= low < high:
            raise ValidationError(
                "`limits` must be the lowest and the highest dose, "
                f"such as (5, 80). Got {self.limits!r}."
            )

    def _learn(self, table: pd.DataFrame, log: list[str]):
        names = self._choose(table, log)
        whole = table[names].notna().all(axis=1)
        if not whole.all():
            log.append(
                f"{(~whole).sum()} test(s) without all of "
                f"{', '.join(names)} were not used."
            )
        used = table[whole].reset_index(drop=True)
        _enough(used, _ADVICE)
        if "date" in used:
            used = used.sort_values(
                "date", kind="stable", ignore_index=True
            )
        else:
            log.append(
                "The tests have no date. They were read in the order "
                "of the table, from the oldest to the newest."
            )
        X = _levels(used, names)
        y = np.log(used["dose"].to_numpy(float))
        self.features_ = names
        self._replay(used, X, y)
        self._model = self._new_model().fit(X, y)
        self._low, self._high = X.min(axis=0), X.max(axis=0)
        slopes = getattr(self._model, "slopes", None)
        self.effects_ = pd.Series(dtype=float, name="effect")
        if slopes is not None:
            change = 100 * np.expm1(slopes * X.std(axis=0))
            self.effects_ = pd.Series(change, names, name="effect")
            _tell_slope(float(slopes[0]), log)
        self.data_ = table
        last = self.comparison_.loc["last jar test", "error"]
        if self.error_ >= last:
            log.append(
                f"The usual error of the advice, {self.error_:.0f}%, "
                "is not better than keeping the dose of the last jar "
                f"test, {last:.0f}%. Do not use it yet."
            )
        return self._finish(log)

    def _choose(self, table: pd.DataFrame, log: list[str]):
        """Return the quantities to use, the turbidity first."""
        if self.correction == "none":
            return ["turbidity"]
        others = [n for n in RAW if n != "turbidity"]
        if self.features is not None:
            if isinstance(self.features, str):
                raise ValidationError(
                    "`features` must be a list, such as ['ph']."
                )
            asked = [n for n in self.features if n != "turbidity"]
            wrong = [n for n in asked if n not in table]
            if wrong:
                have = [n for n in others if n in table]
                raise ValidationError(
                    f"The tests have no {', '.join(wrong)}. They "
                    f"have: {', '.join(['turbidity', *have])}."
                )
            return ["turbidity", *asked]
        names = ["turbidity"]
        for name in others:
            if name not in table:
                continue
            if table[name].notna().mean() < 0.8:
                log.append(
                    f"`{name}` is missing in many tests, so it was "
                    "not used."
                )
            elif table[name].nunique() > 1:
                names.append(name)
        return names

    def _new_model(self) -> _Linear | _Trees:
        return _Trees() if self.correction == "trees" else _Linear(1)

    def _replay(
        self, used: pd.DataFrame, X: NDArray, y: NDArray
    ) -> None:
        """Advise each test with the earlier ones only."""
        n = len(y)
        start = max(_ADVICE // 2, n // 3)
        step = max(1, int(np.ceil((n - start) / _REFITS)))
        found, curve = np.full((2, n), np.nan)
        for i in range(start, n, step):
            now = slice(i, i + step)
            model = self._new_model().fit(X[:i], y[:i])
            found[now] = model.predict(X[now])
            simple = _Linear(0).fit(X[:i, :1], y[:i])
            curve[now] = simple.predict(X[now, :1])
        gap = np.abs(found - y)
        half = np.full(n, np.nan)
        miss = goal = 1 - self.coverage
        for i in range(start, n + 1):
            past = gap[max(start, i - _RECENT) : i]
            width = _quantile(past, miss)
            if i == n:
                break
            half[i] = width
            if np.isfinite(width):
                # Wider after a miss, a little narrower after a hit.
                miss += 0.03 * (goal - (gap[i] > width))
                miss = float(np.clip(miss, goal / 10, 3 * goal))
        if not np.isfinite(width):
            # Too few errors for this coverage: the largest, and more.
            width = 1.5 * past.max()
        self._half = float(width)
        part = slice(start, n)
        out = pd.DataFrame(
            {
                "turbidity": np.exp(X[part, 0]),
                "best": np.exp(y[part]),
                "dose": np.exp(found[part]),
                "low": np.exp(found[part] - half[part]),
                "high": np.exp(found[part] + half[part]),
            }
        )
        out["inside"] = (gap[part] <= half[part]).astype(object)
        out.loc[~np.isfinite(half[part]), "inside"] = None
        if "date" in used:
            dates = used["date"].iloc[part].to_numpy()
            out.insert(0, "date", dates)
        self.tested_ = out
        judged = np.isfinite(half[part])
        hits = gap[part][judged] <= half[part][judged]
        self.covered_ = float(hits.mean()) if len(hits) else np.nan
        last = y[start - 1 : n - 1]
        self.comparison_ = pd.DataFrame.from_dict(
            {
                "advisor": _score(found[part] - y[part]),
                "curve alone": _score(curve[part] - y[part]),
                "last jar test": _score(last - y[part]),
            },
            orient="index",
        )
        self.error_ = float(self.comparison_.loc["advisor", "error"])

    def _refuse(self, X: NDArray) -> NDArray:
        """Say why each water has no advice, or nothing."""
        reason = np.full(len(X), "", dtype=object)
        for j, name in enumerate(self.features_):
            low, high = self._low[j], self._high[j]
            # The turbidity is on a logarithm: 10% of its value.
            room = _BEYOND * (1 if j == 0 else high - low)
            label = "pH" if name == "ph" else name.replace("_", " ")
            for wrong, text in (
                (np.isnan(X[:, j]), f"No {label}"),
                (
                    X[:, j] > high + room,
                    f"The {label} is higher than in all the jar tests",
                ),
                (
                    X[:, j] < low - room,
                    f"The {label} is lower than in all the jar tests",
                ),
            ):
                reason[wrong & (reason == "")] = text
        return reason


class _Linear:
    """Logarithm of the dose: a line, with a small penalty.

    The penalty does not touch the first column, the turbidity.
    """

    def __init__(self, penalty: float) -> None:
        self.penalty = penalty

    def fit(self, X: NDArray, y: NDArray) -> _Linear:
        self.middle, size = X.mean(axis=0), X.std(axis=0)
        self.size = np.where(size > 0, size, 1.0)
        Z = (X - self.middle) / self.size
        stop = np.full(X.shape[1], float(self.penalty))
        # Never exactly singular, when all the values are the same.
        stop[0] = 1e-9
        self.level = y.mean()
        right = Z.T @ (y - self.level)
        slopes = np.linalg.solve(Z.T @ Z + np.diag(stop), right)
        self.slopes = slopes / self.size
        return self

    def predict(self, X: NDArray) -> NDArray:
        return self.level + (X - self.middle) @ self.slopes


class _Trees:
    """The curve, and small trees for what it leaves."""

    def fit(self, X: NDArray, y: NDArray) -> _Trees:
        self.curve = _Linear(0).fit(X[:, :1], y)
        self.trees = HistGradientBoostingRegressor(
            max_iter=60,
            learning_rate=0.08,
            max_depth=3,
            min_samples_leaf=5,
            early_stopping=False,
            random_state=0,
        ).fit(X, y - self.curve.predict(X[:, :1]))
        return self

    def predict(self, X: NDArray) -> NDArray:
        return self.curve.predict(X[:, :1]) + self.trees.predict(X)


def read_doses(
    data: Any,
    goal: float,
    columns: Mapping[str, str] | None,
    log: list[str],
) -> pd.DataFrame:
    """Return the tests whose best dose is known."""
    if isinstance(data, pd.DataFrame):
        names = data.rename(columns=dict(columns or {}))
        if {"turbidity", "dose"} <= set(names) and not (
            {"settled_turbidity", "settled turbidity"} & set(names)
        ):
            table = names.copy()
        else:
            data = JarTest(goal).fit(data, columns=columns)
    elif not isinstance(data, JarTest):
        data = JarTest(goal).fit(data, columns=columns)
    if isinstance(data, JarTest):
        table = data.to_frame()
    if "status" in table:
        other = table["status"] != "found"
        if other.any():
            log.append(
                f"{other.sum()} jar test(s) without a clear best dose "
                "were not used."
            )
        table = table[~other]
    if "turbidity" not in table:
        raise ValidationError(
            "The jar tests have no raw turbidity. Add a column "
            "`turbidity` with the raw water of each test."
        )
    if "date" in table:
        table = table.assign(date=pd.to_datetime(table["date"]))
    kept = ["date", *RAW, "dose"]
    table = table[[n for n in kept if n in table]]
    good = (table["turbidity"] > 0) & (table["dose"] > 0)
    if "date" in table:
        good &= table["date"].notna()
    if not good.all():
        log.append(
            f"{(~good).sum()} test(s) without a date, a turbidity or "
            "a dose were not used."
        )
    return table[good].reset_index(drop=True)


def _enough(table: pd.DataFrame, least: int) -> None:
    if len(table) < least:
        raise ValidationError(
            f"{len(table)} jar test(s) with a best dose are not "
            f"enough. At least {least} are needed, in clear and in "
            "muddy water."
        )


def _to_table(water: Any) -> pd.DataFrame:
    if isinstance(water, pd.DataFrame):
        return water
    if isinstance(water, Mapping):
        rows = {n: np.atleast_1d(v) for n, v in water.items()}
        return pd.DataFrame(rows)
    if isinstance(water, (str, Path)):
        return read_plant(water)
    raise ValidationError(
        "`water` must be a table or a mapping, such as "
        "{'turbidity': 80, 'ph': 6.9}."
    )


def _levels(table: pd.DataFrame, names: list[str]) -> NDArray:
    """Return the quantities, with the turbidity as a logarithm."""
    X = table[names].to_numpy(dtype=float, copy=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        X[:, 0] = np.where(X[:, 0] > 0, np.log(X[:, 0]), np.nan)
    return X


def _quantile(past: NDArray, miss: float) -> float:
    """Return the width that new errors pass with this chance."""
    rank = int(np.ceil((len(past) + 1) * (1 - miss)))
    if rank > len(past):
        # The largest error is the best guess once there are many.
        full = len(past) >= _RECENT // 2
        return float(past.max()) if full else np.nan
    return float(np.sort(past)[rank - 1])


def _score(gap: NDArray) -> dict[str, float]:
    """Return the errors of doses, from logarithms."""
    share = np.expm1(gap)
    return {
        "error": float(100 * np.median(np.abs(share))),
        "bias": float(100 * np.expm1(np.median(gap))),
        "too_low": float((share < -0.15).mean()),
    }


def _tell_slope(slope: float, log: list[str]) -> None:
    if slope <= 0:
        log.append(
            "The dose does not rise with the turbidity in these "
            "tests. Check the columns and the goal before you use it."
        )
