from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ..api.docs import SHARED_DOCS
from ..api.registry import register
from ..api.typing import NDArray
from ..base import BaseSurveyModel
from ..compat.sklearn import DURATION, FRACTION, POSITIVE
from ..decorators import with_docs
from ..exceptions import ValidationError
from ..io import read_plant

if TYPE_CHECKING:
    from matplotlib.axes import Axes

_RAIN = re.compile(r"rain|pluie|precip", re.IGNORECASE)
#: Steps of rain that the model looks at, the last ones in detail.
_BINS = (0, 1, 2, 3, 4, 6, 8, 12, 18, 24, 48)
#: Parts of the record, after the first, that are forecast in turn.
_FOLDS = 5
_LEAST = 300


@register(
    "treatment.turbidity_forecast",
    summary="Turbidity of the raw water some hours ahead",
    status="experimental",
    assumptions=(
        "The rain or the mud is measured upstream, and it reaches the "
        "plant with a delay. The next floods are like the known ones."
    ),
)
@with_docs(SHARED_DOCS)
class TurbidityForecast(BaseSurveyModel):
    """Forecast the turbidity some hours ahead, from upstream.

    The rain that falls upstream, or the mud that passes a sensor
    there, reaches the plant later. This time is enough to do a jar
    test and to prepare the product.

    Parameters
    ----------
    ahead : str, default="4h"
        How long before. It cannot be much longer than the time of
        the water between the rain gauge and the plant: look at
        ``delay_``.
    alert : float, optional
        Turbidity that needs an action (NTU). By default, three times
        the usual one.
    coverage : float, default=0.9
        Part of the values that must be in the range.
    %(verbose)s

    Attributes
    ----------
    delay_ : Series
        For each gauge or sensor upstream, the time (hours) after
        which the turbidity follows it best. NaN if it never does.
    alert_ : float
        The turbidity of the alert (NTU).
    tested_ : DataFrame
        Forecast of the later parts of the record by a model that
        knew only the earlier ones: ``date``, ``turbidity``,
        ``forecast``, ``low``, ``high`` and ``now``, the turbidity
        when the forecast was made.
    comparison_ : DataFrame
        For the forecast and for "the water stays as it is now":
        usual ``error`` (percent) in floods, ``floods_seen``, the
        part of the floods announced at least ``ahead`` before, and
        ``false_alerts``, the alerts without a flood, each month.
    floods_ : int
        Floods in the tested part. With fewer than 5, the numbers of
        ``comparison_`` say little.

    Notes
    -----
    A flood is a time above ``alert_``, and two floods are separated
    by 24 hours at least.

    The forecast cannot go much above the largest flood of the
    record.

    Examples
    --------
    >>> import watex as wx
    >>> plant = wx.simulate_plant(faults=False)
    >>> forecast = wx.TurbidityForecast("3h").fit(plant.records)
    >>> float(forecast.delay_["rain"])
    5.0
    """

    _kind = "Turbidity forecast"
    _reader = staticmethod(read_plant)
    _results = {
        "delay": "h",
        "alert": "NTU",
        "floods": "",
    }
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "ahead": DURATION,
        "alert": [*POSITIVE, None],
        "coverage": FRACTION,
    }

    def __init__(
        self,
        ahead: str = "4h",
        *,
        alert: float | None = None,
        coverage: float = 0.9,
        verbose: int | bool | None = None,
    ) -> None:
        self.ahead = ahead
        self.alert = alert
        self.coverage = coverage
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: Any,
        *,
        rain: Sequence[str] | None = None,
        upstream: Sequence[str] | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> TurbidityForecast:
        """Learn from a record, and test the forecast forward.

        Parameters
        ----------
        %(data_survey)s
            ``date``, ``turbidity`` (NTU) and one column of rain (mm
            in each step) for each gauge, every hour or more often.
        rain : list of str, optional
            Columns of the rain. By default, those whose name says
            rain, ``pluie`` or ``precipitation``.
        upstream : list of str, optional
            Columns of the turbidity or the flow at a place upstream.
            With them, the rain is not needed.
        %(columns)s
        %(sheet)s

        Returns
        -------
        TurbidityForecast
            The fitted object.
        """
        log: list[str] = []
        table = read_plant(data, columns=columns, sheet=sheet)
        self._rivers = _check_names(table, upstream)
        self._gauges = _find_rain(table, rain, bool(self._rivers))
        names = self._gauges, self._rivers
        table, self._step = _regular(table, *names, log)
        steps = pd.Timedelta(self.ahead) / self._step
        self._ahead = max(1, round(steps))
        if abs(steps - self._ahead) > 0.01:
            log.append(
                f"The record has one value each {self._step}, so the "
                f"forecast is for {self._ahead * self._step}."
            )
        level = np.log(table["turbidity"].clip(lower=0.1))
        usual = float(np.exp(level.median()))
        self.alert_ = float(self.alert or 3 * usual)
        self.delay_ = self._find_delay(table, level)
        X = self._features(table)
        # What must be forecast is the change, not the level.
        change = (level.shift(-self._ahead) - level).to_numpy(float)
        good = np.isfinite(X).all(axis=1) & np.isfinite(change)
        if good.sum() < _LEAST:
            raise ValidationError(
                f"{good.sum()} complete rows are not enough: at least "
                f"{_LEAST} with rain and turbidity are needed."
            )
        self._test(table, X, change, good, log)
        self._model = _new_model().fit(X[good], change[good])
        self.data_ = table
        self._tell(log)
        return self._finish(log)

    @with_docs(SHARED_DOCS)
    def predict(self, data: Any = None) -> pd.DataFrame:
        """Forecast the turbidity after the last row of a record.

        Parameters
        ----------
        data : DataFrame or path, optional
            The last days, with the same columns as in ``fit``: at
            least 48 steps. By default, the end of the known record.

        Returns
        -------
        DataFrame
            One row: ``date`` of the forecast, ``now``, ``forecast``,
            ``low``, ``high`` (NTU), ``chance`` to pass the alert,
            and ``warning``, True when the forecast passes it.
        """
        self._check_fitted()
        table = self.data_
        if data is not None:
            table = read_plant(data)
            names = self._gauges, self._rivers
            needed = ["turbidity", *names[0], *names[1]]
            if not set(needed) <= set(table):
                raise ValidationError(
                    f"The record needs: {', '.join(needed)}."
                )
            table, _ = _regular(table, *names, [], self._step)
        X = self._features(table)[-1:]
        if not np.isfinite(X).all():
            raise ValidationError(
                "The last rows have missing values, or fewer "
                f"than {_BINS[-1]} steps are there: no forecast."
            )
        now = float(table["turbidity"].iloc[-1])
        level = np.log(max(now, 0.1)) + self._model.predict(X)[0]
        # The errors of the forecasts that saw the water move as much.
        gap = self._gaps(np.array([level - np.log(max(now, 0.1))]))[0]
        low, high = np.quantile(gap, self._tails())
        return pd.DataFrame(
            {
                "date": [
                    table["date"].iloc[-1] + self._ahead * self._step
                ],
                "now": now,
                "forecast": np.exp(level),
                "low": np.exp(level + low),
                "high": np.exp(level + high),
                "chance": np.mean(level + gap > np.log(self.alert_)),
                "warning": np.exp(level) > self.alert_,
            }
        )

    @with_docs(SHARED_DOCS)
    def plot(self, *, ax: Axes | None = None) -> Axes:
        """Draw the largest tested flood and its forecast.

        Parameters
        ----------
        %(ax)s

        Returns
        -------
        matplotlib Axes
        """
        from ._plot import plot_forecast

        self._check_fitted()
        return plot_forecast(self, ax)

    def _tails(self) -> list[float]:
        rest = (1 - self.coverage) / 2
        return [rest, 1 - rest]

    def _features(self, table: pd.DataFrame) -> NDArray:
        """Return the state of the water, and the rain so far."""
        level = np.log(table["turbidity"].clip(lower=0.1))
        out = [level, level - level.shift(1), level - level.shift(3)]
        for name in self._gauges:
            total = table[name].cumsum()
            # A gap in the rain leaves the next steps unknown.
            known = table[name].isna().cumsum()
            for near, far in zip(_BINS, _BINS[1:], strict=False):
                fell = total.shift(near) - total.shift(far)
                holes = known.shift(near) - known.shift(far)
                out.append(fell.where(holes == 0))
        for name in self._rivers:
            above = np.log(table[name].clip(lower=0.1))
            out.append(above - level)
            out += [above.diff(k) for k in (1, 3, 6, 12, 24)]
        return np.column_stack(out).astype(float)

    def _find_delay(
        self, table: pd.DataFrame, level: pd.Series
    ) -> pd.Series:
        """Find when the turbidity rises after the rain."""
        hours = self._step / pd.Timedelta("1h")
        rise = level.diff().clip(lower=0)
        out = {}
        most = int(72 / hours)
        for name in (*self._gauges, *self._rivers):
            sign = table[name]
            if name in self._rivers:
                sign = np.log(sign.clip(lower=0.1)).diff()
                sign = sign.clip(lower=0)
            link = [rise.corr(sign.shift(k)) for k in range(most + 1)]
            link = np.nan_to_num(link)
            # A weaker link does not help, even when it is not chance.
            known = (rise.notna() & sign.notna()).sum()
            sure = link.max() > max(0.15, 5 / np.sqrt(max(known, 1)))
            out[name] = link.argmax() * hours if sure else np.nan
        return pd.Series(out, name="delay")

    def _test(
        self,
        table: pd.DataFrame,
        X: NDArray,
        change: NDArray,
        good: NDArray,
        log: list[str],
    ) -> None:
        """Forecast each part of the record from the earlier ones."""
        rows = np.flatnonzero(good)
        parts = np.array_split(rows, _FOLDS + 1)
        found = np.full(len(X), np.nan)
        for k in range(1, _FOLDS + 1):
            # The end of the past is not known yet at the start.
            past = rows[rows < parts[k][0] - self._ahead]
            model = _new_model().fit(X[past], change[past])
            found[parts[k]] = model.predict(X[parts[k]])
        level = np.log(table["turbidity"].clip(lower=0.1)).to_numpy()
        tested = np.flatnonzero(np.isfinite(found))
        moved = found[tested]
        self._pairs = moved, change[tested] - moved
        gap = self._gaps(moved)
        low, high = np.quantile(gap, self._tails(), axis=1)
        ahead = level[tested] + moved
        dates = table["date"].iloc[tested] + self._ahead * self._step
        self.tested_ = pd.DataFrame(
            {
                "date": dates.to_numpy(),
                "turbidity": np.exp(level[tested] + change[tested]),
                "forecast": np.exp(ahead),
                "low": np.exp(ahead + low),
                "high": np.exp(ahead + high),
                "now": np.exp(level[tested]),
            }
        )
        self._compare(log)

    def _gaps(self, moved: NDArray) -> NDArray:
        """Return the errors of the forecasts most like each one."""
        order = np.argsort(self._pairs[0], kind="stable")
        known, gap = self._pairs[0][order], self._pairs[1][order]
        size = min(200, len(gap))
        start = np.searchsorted(known, moved) - size // 2
        start = np.clip(start, 0, len(gap) - size)
        return gap[start[:, None] + np.arange(size)]

    def _compare(self, log: list[str]) -> None:
        table = self.tested_
        hours = self._step / pd.Timedelta("1h")
        rest = max(1, round(24 / hours))
        water = table["turbidity"].to_numpy()
        floods = _events(water > self.alert_, rest)
        self.floods_ = len(floods)
        high = water > self.alert_
        months = len(table) * hours / 730.5
        rows = {}
        for name, column in (
            ("forecast", "forecast"),
            ("stays as now", "now"),
        ):
            said = table[column].to_numpy() > self.alert_
            gap = np.abs(table[column].to_numpy() / water - 1)
            # Row i speaks of its own date, and was known before.
            hit = [said[start] for start, _ in floods]
            wrong = 0
            for start, stop in _events(said, rest):
                near = slice(max(0, start - rest), stop + rest)
                wrong += not high[near].any()
            rows[name] = {
                "error": (
                    100 * np.median(gap[high])
                    if high.any()
                    else np.nan
                ),
                "floods_seen": np.mean(hit) if hit else np.nan,
                "false_alerts": wrong / months,
            }
        self.comparison_ = pd.DataFrame.from_dict(rows, orient="index")
        if self.floods_ < 5:
            log.append(
                f"The tested part has only {self.floods_} flood(s) "
                f"above {self.alert_:.0f} NTU. Wait for more before "
                "you trust the forecast."
            )

    def _tell(self, log: list[str]) -> None:
        hours = self._ahead * self._step / pd.Timedelta("1h")
        lost = self.delay_[self.delay_.isna()].index
        if len(lost):
            log.append(
                f"The turbidity does not follow {', '.join(lost)}."
            )
        better = self.comparison_.loc["forecast"]
        simple = self.comparison_.loc["stays as now"]
        if (
            better["error"] >= simple["error"]
            or better["floods_seen"] <= simple["floods_seen"]
        ):
            log.append(
                "The forecast is not better than saying that the "
                "water stays as it is now. Do not use it."
            )
        best = self.delay_.max()
        if hours > best:
            log.append(
                f"The water comes about {best:g} h after the signal "
                f"upstream, so a forecast {hours:g} h ahead must "
                "guess. Take a shorter `ahead`, or a gauge further "
                "upstream."
            )


def _new_model() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=150,
        learning_rate=0.08,
        max_leaf_nodes=15,
        min_samples_leaf=10,
        early_stopping=False,
        random_state=0,
    )


def _find_rain(
    table: pd.DataFrame, rain: Sequence[str] | None, river: bool
) -> list[str]:
    if "turbidity" not in table:
        raise ValidationError("The record has no raw turbidity.")
    if rain is not None:
        return _check_names(table, rain)
    names = [n for n in table if _RAIN.search(str(n))]
    if not names and not river:
        raise ValidationError(
            "The record has no rain. Name its columns with `rain`, "
            "such as ['station A'], or those of a sensor in the river "
            "with `upstream`."
        )
    return names


def _check_names(
    table: pd.DataFrame, names: Sequence[str] | None
) -> list[str]:
    names = [names] if isinstance(names, str) else list(names or ())
    missing = [n for n in names if n not in table]
    if missing:
        raise ValidationError(
            f"The record has no column {', '.join(missing)}. It has: "
            f"{', '.join(map(str, table.columns))}."
        )
    return names


def _regular(
    table: pd.DataFrame,
    gauges: list[str],
    rivers: list[str],
    log: list[str],
    step: pd.Timedelta | None = None,
) -> tuple[pd.DataFrame, pd.Timedelta]:
    """Return one row for each step of time."""
    if step is None:
        step = table["date"].diff().median()
        if pd.isna(step) or step > pd.Timedelta("3h"):
            raise ValidationError(
                "A forecast needs at least one value every 3 hours."
            )
    parts = table.set_index("date").resample(step, origin="start")
    out = pd.DataFrame(
        {
            "turbidity": parts["turbidity"].mean(),
            # Without `min_count`, no rain gauge would mean no rain.
            **{n: parts[n].sum(min_count=1) for n in gauges},
            **{n: parts[n].mean() for n in rivers},
        }
    )
    gaps = int(out["turbidity"].isna().sum())
    if gaps:
        log.append(
            f"{gaps} step(s) without a turbidity were not used."
        )
    return out.reset_index(), step


def _events(high: NDArray, rest: int) -> list[tuple[int, int]]:
    """Group the rows above the alert that are close in time."""
    rows = np.flatnonzero(high)
    if not len(rows):
        return []
    cuts = np.flatnonzero(np.diff(rows) > rest)
    starts = np.r_[rows[0], rows[cuts + 1]]
    stops = np.r_[rows[cuts], rows[-1]]
    return [
        (int(a), int(b) + 1)
        for a, b in zip(starts, stops, strict=True)
    ]
