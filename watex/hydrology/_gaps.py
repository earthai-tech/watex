from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.utils import check_random_state

from ..api.docs import SHARED_DOCS
from ..api.progress import current_tracker
from ..api.registry import Reference, register
from ..api.typing import NDArray, SurveyLike
from ..base import BaseSurveyModel
from ..compat.sklearn import DURATION, SEED, StrOptions
from ..decorators import with_docs
from ..exceptions import SurveyError
from ..io import read_river
from ..utils.validation import check_option
from ._power import TAILS, fit_limit, fit_power
from ._rating import fit_rating
from ._series import (
    HOUR,
    Memory,
    as_river,
    bridge,
    draw_errors,
    error_memory,
    history_features,
    log_values,
    moved_by,
    regular,
    travel_time,
    usual_step,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes

METHODS = ("season", "rating", "trees")
MEASURED, ESTIMATED = "measured", "estimated"
SEASON, MISSING = "season only", "missing"
SOURCES = (MEASURED, ESTIMATED, SEASON, MISSING)
_FOLDS = 5
# Days around the same date of the year.
_SEASON_WIDTH = 20.0


# Limits between small, usual and large fluxes, as quantiles.
_LEVELS = (0.0, 0.5, 0.8, 0.95, 0.99, 1.0)


class _Correction(NamedTuple):
    """Usual error of a method from the lowest to the highest flux.

    A model is often too low in the largest floods, which carry most
    of the matter. The hidden periods show by how much.
    """

    level: NDArray
    offset: NDArray
    spread: NDArray
    #: Error of the offset: few floods say little.
    unsure: NDArray

    @classmethod
    def learn(
        cls, errors: NDArray, level: NDArray, block: NDArray
    ) -> _Correction:
        """Measure the errors of each level.

        ``block`` is the hidden period of each value: the values of
        one period are alike, so they count as one.
        """
        whole = max(float(np.sqrt(np.mean(errors**2))), 1e-9)
        limits = np.unique(np.quantile(level, _LEVELS))
        place = np.searchsorted(limits, level, side="right") - 1
        place = np.clip(place, 0, max(len(limits) - 2, 0))
        rows = []
        for k in np.unique(place):
            here = place == k
            e, number = errors[here], len(np.unique(block[here]))
            # With few periods, stay near the errors of all levels.
            weight = number / (number + 2)
            offset = weight * e.mean()
            spread = np.sqrt(
                weight * np.mean((e - offset) ** 2)
                + (1 - weight) * whole**2
            )
            unsure = spread / np.sqrt(number)
            rows.append(
                (np.median(level[here]), offset, spread, unsure)
            )
        return cls(*np.array(rows).T)

    def at(self, name: str, level: NDArray) -> NDArray:
        """Return one of the fields for each value."""
        return np.interp(level, self.level, getattr(self, name))


class _Error(NamedTuple):
    """Errors of one method on values that it has not seen."""

    correction: _Correction
    #: Errors divided by their spread, sorted.
    shape: NDArray
    memory: Memory


@register(
    "river.gaps",
    summary="Missing values of a river station, with their interval",
    status="experimental",
    assumptions=(
        "The river behaves in the gaps as in the periods that were "
        "measured. A sensor that fails only in the largest floods "
        "breaks this."
    ),
    reference=Reference(
        authors=(
            "Lepage, H.",
            "Gruat, A.",
            "Thollet, F.",
            "Le Coz, J.",
            "Coquery, M.",
            "Masson, M.",
            "Dabrin, A.",
            "Radakovitch, O.",
            "Labille, J.",
            "Ambrosi, J.-P.",
            "Delanghe, D.",
            "Raimbault, P.",
        ),
        year=2022,
        title=(
            "Concentrations and fluxes of suspended particulate "
            "matter and associated contaminants in the Rhône River "
            "from Lake Geneva to the Mediterranean Sea"
        ),
        journal="Earth System Science Data",
        volume="14",
        pages="2369-2384",
        doi="10.5194/essd-14-2369-2022",
    ),
)
@with_docs(SHARED_DOCS)
class GapFiller(BaseSurveyModel):
    """Estimate the missing values of a river station.

    A sensor gets dirty, or is out of the water, often during the
    flood that matters most. WATex learns from the periods that were
    measured, hides some of them to test itself, and keeps the method
    that finds them best. Each value says if it was measured or
    estimated.

    Parameters
    ----------
    target : str, default="concentration"
        Column to complete: ``"concentration"``, ``"turbidity"``,
        ``"flow"``, or another column of your table with values of 0
        or more.
    method : {"auto", "rating", "trees", "season"}, default="auto"
        ``"rating"`` uses the flow only: ``C = a * Q**b``.
        ``"trees"`` corrects it with all the columns, what they did
        in the last days, and the other stations. ``"season"`` uses
        the same time of the year. ``"auto"`` tests them.
    step : str, optional
        Time between two values of the result, such as ``"1h"`` or
        ``"1D"``. By default, the usual step of the data.
    max_gap : str, optional
        Longer gaps stay empty, such as ``"30D"``. By default, all
        of them are estimated.
    hidden : str, optional
        Length of the periods that are hidden for the test. By
        default, the usual length of the gaps that last a day or
        more, up to 30 days.
    max_travel : str, default="5D"
        Longest time that the water needs between two stations.
    random_state : int, default=0
        The same number gives the same result.
    %(verbose)s

    Attributes
    ----------
    data_ : DataFrame
        The complete series, one row for each step: ``date``, the
        columns of the station, the target with its 90 percent limits
        ``low`` and ``high``, and ``source``: ``"measured"``,
        ``"estimated"``, ``"season only"`` when no other column was
        known, or ``"missing"``.
    method_ : str
        The method that was kept.
    scores_ : DataFrame
        For each method, on the periods that were hidden:
        ``error_factor`` (1.5 is 50 percent more or less), ``nse``
        and ``kge`` (1 is perfect), ``bias`` of the mean (percent),
        and ``coverage``, the percentage of the values inside their
        90 percent interval.
    filled_ : float
        Part of the steps that was estimated (percent).
    gaps_ : DataFrame
        ``start``, ``end``, ``days`` and ``source`` of each gap.
    travel_time_ : dict
        For each other station, the time that the water needs to
        arrive (hours). It is negative for a station downstream.
    fit_log_ : list of str
        What WATex decided, and what to check.

    Notes
    -----
    The values measured just before and after a gap also say if the
    model was too high or too low there. This error is carried into
    the gap, and is forgotten little by little. The interval is
    therefore narrow at the sides of a gap and wide in its middle.

    A column that is missing in most of the gaps is not used: a
    turbidity that stops with the sensor would make the test look
    perfect, and then be absent when it is needed.

    The scores are honest only if the hidden periods look like the
    real gaps. If the sensor failed in the largest floods, the real
    errors are larger.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> import watex as wx
    >>> date = pd.date_range("2024-01-01", periods=400)
    >>> flow = 50 + 40 * np.sin(np.arange(400) / 9)
    >>> river = pd.DataFrame(
    ...     {"date": date, "flow": flow, "mes": 0.02 * flow**1.8}
    ... )
    >>> river.loc[100:110, "mes"] = np.nan
    >>> filler = wx.GapFiller(method="rating").fit(river)
    >>> filler.data_["source"].value_counts().to_dict()
    {'measured': 389, 'estimated': 11}
    """

    _kind = "Missing data"
    _reader = staticmethod(read_river)
    _results = {"method": "", "filled": "%"}
    _parameter_constraints: ClassVar[dict[str, Any]] = {
        "target": [str],
        "method": [StrOptions(("auto", *reversed(METHODS)))],
        "step": [*DURATION, None],
        "max_gap": [*DURATION, None],
        "hidden": [*DURATION, None],
        "max_travel": DURATION,
        "random_state": SEED,
    }

    def __init__(
        self,
        target: str = "concentration",
        *,
        method: str = "auto",
        step: str | None = None,
        max_gap: str | None = None,
        hidden: str | None = None,
        max_travel: str = "5D",
        random_state: Any = 0,
        verbose: int | bool | None = None,
    ) -> None:
        self.target = target
        self.method = method
        self.step = step
        self.max_gap = max_gap
        self.hidden = hidden
        self.max_travel = max_travel
        self.random_state = random_state
        self.verbose = verbose

    @with_docs(SHARED_DOCS)
    def fit(
        self,
        data: SurveyLike,
        *,
        stations: Mapping[str, SurveyLike] | None = None,
        columns: Mapping[str, str] | None = None,
        sheet: str | int | None = None,
    ) -> GapFiller:
        """Learn from the measured periods and complete the others.

        Parameters
        ----------
        %(data_survey)s
            Table of the station, as for :func:`~watex.read_river`.
            Every column with numbers can help, such as the rain.
        stations : dict, optional
            Tables of other stations of the river, by name. They help
            most when they were measuring during the gaps.
        %(columns)s
        %(sheet)s

        Returns
        -------
        GapFiller
            The fitted object.
        """
        frame = (
            as_river(data)
            if columns is None and sheet is None
            else read_river(data, columns=columns, sheet=sheet)
        )
        log = list(frame.attrs["log"])
        check_option(
            self.target, [c for c in frame if c != "date"], "target"
        )
        step = to_time(self.step) or usual_step(frame["date"])
        grid = regular(frame, step)
        values = grid[self.target].to_numpy()
        known = np.isfinite(values)
        if known.sum() < 30:
            raise SurveyError(
                f"`{self.target}` has {known.sum()} value(s) with a "
                f"step of {step}. At least 30 are needed to learn."
            )
        if (values[known] < 0).any():
            raise SurveyError(
                f"`{self.target}` has values below 0, which cannot "
                "be completed on a logarithmic scale."
            )
        self._step = step
        y = log_values(values)
        gaps = _find_gaps(grid["date"], known, step)
        self._allowed = self._to_fill(known, gaps)
        found = self._features(grid, y, stations or {}, log)
        features = self._keep_known(found, log)
        folds = self._hide(known, gaps, log)

        methods = METHODS if self.method == "auto" else (self.method,)
        if "flow" not in features.columns or self.target == "flow":
            if self.method == "rating":
                raise SurveyError(
                    "The rating curve needs the column 'flow', and "
                    "another target."
                )
            methods = tuple(m for m in methods if m != "rating")
        if features.shape[1] == 0:
            if self.method == "trees":
                raise SurveyError(
                    "The method 'trees' needs another column, such "
                    "as the flow, or other stations."
                )
            methods = tuple(m for m in methods if m != "trees")
        self._x, self._y = features, y
        self._day = grid["date"].dt.day_of_year.to_numpy(dtype=float)
        self._two_parts = False
        if self.target == "concentration" and "flow" in features:
            good = known & np.isfinite(features["flow"].to_numpy())
            if good.sum() >= 30:
                x = np.exp(features["flow"].to_numpy()[good])
                law = fit_rating(x, np.exp(y[good]), "auto", log)
                self._two_parts = len(law.slopes) > 1
        # The season helps where nothing else is known.
        tested = tuple(dict.fromkeys(("season", *methods)))
        self._errors, self._alone, self._tables = {}, {}, {}
        rows = {}
        with current_tracker().stage(
            "hidden periods", len(tested) * _FOLDS
        ) as progress:
            for name in tested:
                found = self._test(name, folds, progress)
                rows[name], self._errors[name], self._tables[name] = (
                    found
                )
        self._factors = {n: r["error_factor"] for n, r in rows.items()}
        self.scores_ = pd.DataFrame(rows).T.loc[
            [m for m in tested if m in methods]
        ]
        self.method_ = str(self.scores_["error_factor"].idxmin())
        if len(methods) > 1:
            log.append(
                "Usual error on hidden periods: "
                + ", ".join(
                    f"x{v:.2f} for {n!r}"
                    for n, v in self.scores_["error_factor"].items()
                )
                + f". {self.method_!r} is used."
            )
        with current_tracker().stage("missing values"):
            self._fill(grid, values, known, gaps, log)
        self._warn_large(grid, known, log)
        return self._finish(log)

    def simulate(
        self, n_draws: int = 100, *, random_state: Any = None
    ) -> Iterator[NDArray]:
        """Draw possible complete series.

        The errors of a gap last some time, as in the river. They do
        not cancel from one hour to the next, so the error of a total
        comes from these series, not from ``low`` and ``high``.

        Parameters
        ----------
        n_draws : int, default=100
        random_state : int, optional
            By default, the one of the object.

        Yields
        ------
        ndarray
            The target at each date of ``data_``. Measured values do
            not change.
        """
        self._check_fitted()
        random = check_random_state(
            self.random_state if random_state is None else random_state
        )
        base = self.data_[self.target].to_numpy()
        source = self.data_["source"].to_numpy()
        for _ in range(n_draws):
            out = base.copy()
            for name, label in self._labels():
                error = self._errors[name]
                place = source == label
                if not place.any():
                    continue
                path = draw_errors(len(out), error.memory, random)
                shape = np.quantile(error.shape, norm.cdf(path[place]))
                # The correction of the floods is not sure either.
                known = error.correction
                moved = known.unsure * random.standard_normal(
                    len(known.unsure)
                )
                move = np.interp(
                    self._level[place], known.level, moved
                )
                out[place] = np.exp(
                    self._middle[place]
                    + self._sd[place] * shape
                    + self._left[place] * move
                )
            yield out

    @with_docs(SHARED_DOCS)
    def plot(
        self,
        kind: str = "series",
        *,
        start: str | None = None,
        end: str | None = None,
        ax: Axes | None = None,
        **style: Any,
    ) -> Axes:
        """Draw the complete series, or the test on hidden periods.

        Parameters
        ----------
        kind : {"series", "methods", "test"}, default="series"
            ``"series"`` shows what was measured and what was
            estimated, under the rain and the flow. ``"methods"``
            draws the measured values and what each method gave
            without them, by default around the largest flood.
            ``"test"`` compares all the hidden values with their
            estimates.
        start, end : str, optional
            Dates to show, such as ``"2024-06"``.
        %(ax)s
        **style : optional
            Look of the figure, such as ``title="Jons"``,
            ``language="fr"``, ``size=(12, 6)``,
            ``colors={"matter": "navy"}``, ``legend="right"`` or
            ``frame="box"``. :func:`watex.set_plot_style` lists all of
            them, and can choose them once for all the figures.

        Returns
        -------
        matplotlib Axes
            The main axes. Its figure holds the other panels.
        """
        from ..plotting._look import read_look
        from ._plot import plot_gaps, plot_methods, plot_test

        self._check_fitted()
        check_option(kind, ("series", "methods", "test"), "kind")
        with read_look(style).drawing() as look:
            if kind == "test":
                return plot_test(self, ax, look)
            draw = plot_methods if kind == "methods" else plot_gaps
            return draw(self, start, end, ax, look)

    def _labels(self) -> list[tuple[str, str]]:
        return [(self.method_, ESTIMATED), ("season", SEASON)]

    def _features(
        self,
        grid: pd.DataFrame,
        y: NDArray,
        stations: Mapping[str, SurveyLike],
        log: list[str],
    ) -> dict[str, dict[str, NDArray]]:
        """Return what can explain the target, for each column."""
        out: dict[str, dict[str, NDArray]] = {}
        step = self._step
        for name in grid:
            if name in ("date", self.target):
                continue
            values = grid[name].to_numpy()
            if not np.isfinite(values).any():
                continue
            if name == "rain":
                out[name] = _rain_features(name, values, step)
            elif np.nanmin(values) >= 0:
                out[name] = history_features(
                    name, log_values(values), step
                )
            else:
                out[name] = history_features(name, values, step)
        self.travel_time_ = {}
        most = int(to_time(self.max_travel) / step)
        start, end = grid["date"].iloc[0], grid["date"].iloc[-1]
        for place, table in stations.items():
            other = as_river(table)
            inside = other["date"].between(start, end + step)
            if not inside.any():
                raise SurveyError(
                    f"The station {place!r} has no date in common "
                    "with this one."
                )
            other = regular(other, step, start, end)
            columns = [
                c
                for c in other
                if c not in ("date", "rain")
                and np.nanmin(other[c], initial=np.inf) >= 0
                and other[c].notna().sum() >= 30
            ]
            logs = {
                c: log_values(other[c].to_numpy()) for c in columns
            }
            # The same quantity shows the travel of the water best.
            first = next(
                (c for c in (self.target, "flow") if c in logs), None
            )
            shift, r = 0, 0.0
            if first is not None:
                here = (
                    y
                    if first == self.target
                    else log_values(grid[first].to_numpy())
                    if first in grid
                    else y
                )
                every = max(1, most // 120)
                shift, r = travel_time(here, logs[first], most, every)
            hours = shift * (step / HOUR)
            self.travel_time_[str(place)] = float(hours)
            log.append(
                f"The station {str(place)!r} looks most like this one "
                f"{abs(hours):g} h "
                f"{'before' if hours >= 0 else 'after'} "
                f"(correlation {r:.2f})."
            )
            for name, values in logs.items():
                label = f"{name} of {place}"
                out[label] = history_features(
                    label, moved_by(values, shift), step
                )
        return out

    def _to_fill(self, known: NDArray, gaps: pd.DataFrame) -> NDArray:
        """Return the steps to estimate."""
        out = ~known
        most = to_time(self.max_gap)
        if most is not None:
            long = gaps[gaps["days"] > most / pd.Timedelta("1D")]
            for start, end in zip(
                long["first"], long["last"], strict=True
            ):
                out[start : end + 1] = False
        return out

    def _keep_known(
        self, found: dict[str, dict[str, NDArray]], log: list[str]
    ) -> pd.DataFrame:
        """Leave out the columns that are missing in the gaps too.

        A turbidity predicts its own concentration very well, but both
        stop with the sensor. With it, the test would be a lie.
        """
        there = {
            name: np.isfinite(next(iter(values.values())))
            for name, values in found.items()
            if values
        }
        out = {k: v for name in there for k, v in found[name].items()}
        index = pd.RangeIndex(len(self._allowed))
        gap = self._allowed
        if not there or not gap.any():
            return pd.DataFrame(out, index=index)
        some = gap & np.any(list(there.values()), axis=0)
        if not some.any():
            if self.method != "auto":
                return pd.DataFrame(out, index=index)
            log.append(
                "No other column was measured in the gaps, so only "
                "the time of the year can help."
            )
            return pd.DataFrame(index=index)
        lost = [n for n, v in there.items() if v[some].mean() < 0.5]
        if self.method == "rating" and "flow" in lost:
            lost.remove("flow")
        if lost:
            were = "it was" if len(lost) == 1 else "they were"
            log.append(
                f"{', '.join(map(repr, lost))} stopped in the gaps "
                f"too, so {were} not used."
            )
        for name in lost:
            for key in found[name]:
                del out[key]
        return pd.DataFrame(out, index=index)

    def _hide(
        self, known: NDArray, gaps: pd.DataFrame, log: list[str]
    ) -> NDArray:
        """Put each measured step in a fold, by long periods."""
        length = to_time(self.hidden)
        if length is None:
            long = gaps["days"][gaps["days"] >= 1]
            days = (
                float(np.clip(long.median(), 1, 30))
                if len(long)
                else 5.0
            )
            length = pd.Timedelta(days=days)
        size = max(int(length / self._step), 2)
        most = known.sum() // (2 * _FOLDS)
        size = int(min(size, max(most, 2)))
        # Count the measured steps, so each period has data.
        block = (np.cumsum(known) - 1) // size
        number = block.max() + 1
        random = check_random_state(self.random_state)
        # Each group of five periods has one in each fold.
        order = np.concatenate(
            [
                random.permutation(_FOLDS)
                for _ in range(number // _FOLDS + 1)
            ]
        )
        days = size * self._step / pd.Timedelta("1D")
        log.append(
            f"The methods were tested on {number} hidden periods of "
            f"{days:.3g} days."
        )
        self._block = block
        return np.where(known, order[np.maximum(block, 0)], -1)

    def _predict(self, name: str, train: NDArray) -> NDArray:
        """Learn on some steps, and return ln(target) for all."""
        y = self._y
        if name == "season":
            return _season(self._day, y, train)
        out = np.full(len(y), np.nan)
        flow = None
        if self.target != "flow" and "flow" in self._x:
            flow = self._x["flow"].to_numpy()
        if flow is None:
            base = np.full(len(y), y[train].mean())
        else:
            good = train & np.isfinite(flow)
            if good.sum() < 10:
                raise SurveyError(
                    "The flow is missing for almost all the measured "
                    f"values of {self.target!r}."
                )
            both = np.exp(flow[good]), np.exp(y[good])
            law = (fit_limit if self._two_parts else fit_power)(*both)
            base = law.log_predict(np.exp(flow))
        if name == "rating":
            return base
        # Without any flow, the trees start from the mean.
        base = np.where(np.isfinite(base), base, y[train].mean())
        x = self._x.assign(
            season_cos=np.cos(2 * np.pi * self._day / 365.25),
            season_sin=np.sin(2 * np.pi * self._day / 365.25),
        ).to_numpy()
        useful = self._x.notna().any(axis=1).to_numpy()
        model = HistGradientBoostingRegressor(
            learning_rate=0.06,
            max_iter=200,
            max_leaf_nodes=15,
            min_samples_leaf=max(5, min(100, int(train.sum() // 50))),
            l2_regularization=10.0,
            early_stopping=False,
            random_state=0,
        )
        good = train & useful
        model.fit(x[good], (y - base)[good])
        out[useful] = base[useful] + model.predict(x[useful])
        return out

    def _level_of(self, found: NDArray) -> NDArray:
        """Return the logarithm of the flux, or of the target."""
        if self.target == "flow" or "flow" not in self._x:
            return found
        flow = self._x["flow"].to_numpy()
        return found + np.where(np.isfinite(flow), flow, 0.0)

    def _test(
        self, name: str, folds: NDArray, progress: Any
    ) -> tuple[dict[str, float], _Error, pd.DataFrame]:
        """Estimate each measured value without its period."""
        y, known = self._y, folds >= 0
        alone = np.full(len(y), np.nan)
        for k in range(_FOLDS):
            hidden = folds == k
            alone[hidden] = self._predict(name, known & ~hidden)[
                hidden
            ]
            progress.step(method=name)
        raw = y - alone
        self._alone[name] = alone
        good = np.isfinite(raw)
        level = self._level_of(alone)
        middle, sd, z = (np.full(len(y), np.nan) for _ in range(3))
        # A period never helps to correct itself.
        for k in range(_FOLDS):
            hidden, rest = (folds == k) & good, (folds != k) & good
            learned = _Correction.learn(
                raw[rest], level[rest], self._block[rest]
            )
            sd[hidden] = learned.at("spread", level[hidden])
            middle[hidden] = alone[hidden] + learned.at(
                "offset", level[hidden]
            )
        z[good] = (y - middle)[good] / sd[good]
        memory = error_memory(z)
        # The errors at both sides of a hidden period help inside it.
        for k in range(_FOLDS):
            hidden = folds == k
            move, kept = bridge(z, good & ~hidden, memory)
            middle[hidden] += (sd * move)[hidden]
            sd[hidden] *= np.sqrt(kept[hidden])
        after = (y - middle)[good] / sd[good]
        learned = _Correction.learn(
            raw[good], level[good], self._block[good]
        )
        error = _Error(learned, np.sort(after), memory)
        # The limits of a period come from the errors of the others,
        # so that the coverage is an honest test.
        mean, low, high = (np.empty(len(after)) for _ in range(3))
        fold = folds[good]
        for k in range(_FOLDS):
            place = fold == k
            others = error._replace(shape=np.sort(after[~place]))
            mean[place], low[place], high[place] = _with_errors(
                middle[good][place], sd[good][place], others
            )
        true = np.exp(y[good])
        table = pd.DataFrame(
            {
                "measured": true,
                "estimate": mean,
                "low": low,
                "high": high,
            },
            index=np.flatnonzero(good),
        )
        return _score(table, (y - middle)[good]), error, table

    def _fill(
        self,
        grid: pd.DataFrame,
        values: NDArray,
        known: NDArray,
        gaps: pd.DataFrame,
        log: list[str],
    ) -> None:
        number = len(grid)
        source = np.full(number, MISSING, dtype=object)
        source[known] = MEASURED
        filled = values.copy()
        low, high = values.copy(), values.copy()
        self._middle = np.full(number, np.nan)
        self._sd = np.zeros(number)
        self._left = np.zeros(number)
        self._level = np.zeros(number)
        for name, label in self._labels():
            left = self._allowed & (source == MISSING)
            if not left.any():
                continue
            fitted = self._predict(name, known)
            place = left & np.isfinite(fitted)
            if not place.any():
                continue
            error = self._errors[name]
            # At the sides of a gap, use errors that are honest: those
            # of the values when they were hidden.
            learned = error.correction
            level = self._level_of(self._alone[name])
            honest = self._y - self._alone[name]
            honest -= learned.at("offset", level)
            honest /= learned.at("spread", level)
            sides = known & np.isfinite(honest)
            move, kept = bridge(honest, sides, error.memory)
            level = self._level_of(fitted)
            spread = learned.at("spread", level)
            middle = fitted + spread * move
            middle += learned.at("offset", level)
            self._middle[place] = middle[place]
            self._left[place] = np.sqrt(kept[place])
            self._sd[place] = (spread * self._left)[place]
            self._level[place] = level[place]
            found = _with_errors(
                self._middle[place], self._sd[place], error
            )
            filled[place], low[place], high[place] = found
            source[place] = label
        data = grid.copy()
        data[self.target] = filled
        data["low"], data["high"], data["source"] = low, high, source
        data.attrs["log"] = []
        self.data_ = data
        share = np.isin(source, (ESTIMATED, SEASON))
        self.filled_ = float(100 * share.mean())
        gaps = gaps.copy()
        gaps["source"] = [
            pd.Series(source[a : b + 1]).mode()[0]
            for a, b in zip(gaps["first"], gaps["last"], strict=True)
        ]
        self.gaps_ = gaps.drop(columns=["first", "last"])
        counts = pd.Series(source).value_counts()
        if counts.get(SEASON, 0):
            log.append(
                f"{100 * counts[SEASON] / number:.0f} percent of the "
                "steps have no other measurement, so they come from "
                "the same time of the year only. Their interval is "
                "wide."
            )
        if counts.get(MISSING, 0):
            log.append(
                f"{100 * counts[MISSING] / number:.0f} percent of the "
                "steps stay empty."
            )

    def _warn_large(
        self, grid: pd.DataFrame, known: NDArray, log: list[str]
    ) -> None:
        """Say if the gaps have flows that were never measured."""
        if self.target == "flow" or "flow" not in grid:
            return
        flow = grid["flow"].to_numpy()
        gap = ~known & np.isfinite(flow)
        both = known & np.isfinite(flow)
        if not gap.any() or not both.any():
            return
        above = flow[gap] > flow[both].max()
        if above.any():
            log.append(
                f"{above.sum()} missing step(s) have a flow above "
                f"all the measured ones ({flow[both].max():.3g} "
                "m3/s). Their estimate is an extrapolation, and its "
                "real error is larger than the interval."
            )


def to_time(text: str | None) -> pd.Timedelta | None:
    """Return a length of time, which can be absent."""
    return None if text is None else pd.Timedelta(text)


def _rain_features(
    name: str, values: NDArray, step: pd.Timedelta
) -> dict[str, NDArray]:
    """Return the rain of the last hours and days."""
    out = {}
    series = pd.Series(values)
    for days in (0.25, 1, 3, 10):
        size = int(pd.Timedelta(days=days) / step)
        if size >= 1:
            total = series.rolling(size, min_periods=1).sum()
            total = total.where(series.notna())
            out[f"{name}, {24 * days:g} h"] = np.log1p(
                total.to_numpy()
            )
    return out


def _season(day: NDArray, y: NDArray, train: NDArray) -> NDArray:
    """Return the mean of the same time of the year."""
    days = np.arange(1, 367)
    count = np.bincount(day[train].astype(int), minlength=367)[1:]
    total = np.bincount(
        day[train].astype(int), weights=y[train], minlength=367
    )[1:]
    apart = np.abs(days[:, None] - days)
    apart = np.minimum(apart, 366 - apart)
    weight = np.exp(-0.5 * (apart / _SEASON_WIDTH) ** 2)
    # A date without data goes back to the mean of the whole series.
    prior = 0.02 * count.sum() / 366 * _SEASON_WIDTH
    mean = y[train].mean()
    table = (weight @ total + prior * mean) / (weight @ count + prior)
    return table[day.astype(int) - 1]


def _with_errors(
    middle: NDArray, sd: NDArray, error: _Error
) -> tuple[NDArray, NDArray, NDArray]:
    """Return the mean and the 90 percent limits of the target."""
    # The mean of exp(error) depends on the spread: use a table.
    spreads = np.linspace(0, sd.max(), 40)
    shape = np.quantile(error.shape, np.linspace(0.0025, 0.9975, 400))
    factors = np.exp(spreads[:, None] * shape).mean(axis=1)
    mean = np.exp(middle) * np.interp(sd, spreads, factors)
    a, b = np.quantile(error.shape, TAILS)
    return mean, np.exp(middle + a * sd), np.exp(middle + b * sd)


def _score(table: pd.DataFrame, errors: NDArray) -> dict[str, float]:
    """Compare the estimates with the values that were hidden."""
    true = table["measured"].to_numpy()
    found = table["estimate"].to_numpy()
    total = np.sum((true - true.mean()) ** 2)
    nse = 1 - np.sum((true - found) ** 2) / total if total else np.nan
    spread = true.std() * found.std()
    r = np.corrcoef(true, found)[0, 1] if spread else 0.0
    kge = 1 - np.sqrt(
        (r - 1) ** 2
        + (found.std() / max(true.std(), 1e-300) - 1) ** 2
        + (found.mean() / true.mean() - 1) ** 2
    )
    inside = (true >= table["low"]) & (true <= table["high"])
    return {
        "error_factor": float(np.exp(np.sqrt(np.mean(errors**2)))),
        "nse": float(nse),
        "kge": float(kge),
        "bias": float(100 * (found.mean() / true.mean() - 1)),
        "coverage": float(100 * inside.mean()),
    }


def _find_gaps(
    dates: pd.Series, known: NDArray, step: pd.Timedelta
) -> pd.DataFrame:
    """List the periods without a value."""
    change = np.diff(np.r_[0, (~known).astype(int), 0])
    first = np.flatnonzero(change == 1)
    last = np.flatnonzero(change == -1) - 1
    return pd.DataFrame(
        {
            "first": first,
            "last": last,
            "start": dates.to_numpy()[first],
            "end": dates.to_numpy()[last],
            "days": (last - first + 1) * (step / pd.Timedelta("1D")),
        }
    )
